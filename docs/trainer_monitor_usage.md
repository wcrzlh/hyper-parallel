# 通用 Trainer monitor 使用说明

适用范围：Base/Text/VLM Trainer，不涉及 RL。需求背景：[Issue #1174](https://github.com/mindspore-ai/hyper-parallel/issues/1174)。
本文维护架构、配置、指标口径和实现边界；排查步骤见 [诊断说明](trainer_monitor_diagnostics.md)，
实测结果、复现入口和未通过项见 [验证报告](trainer_monitor_validation.md)。

## 架构

各图统一配色：**蓝色＝训练生命周期，绿色＝采集，紫色＝汇总与传输，橙色＝输出**。
总图看职责分层；各模块下的分图看数据流和调用顺序。

```mermaid
%%{init: {"themeVariables": {"fontSize": "20px"}, "flowchart": {"nodeSpacing": 25, "rankSpacing": 30}}}%%
flowchart TB
    subgraph A["训练入口"]
        T["Base / Text / VLM Trainer"]
        S["MonitorSession<br/>管理 rank、step、采样和监控生命周期"]
        T --> S
    end
    subgraph B["指标采集"]
        R["显式采集点<br/>数据、loss、梯度、EP、Muon"]
        H["独立 Timers<br/>主机分段计时"]
        F["标准 FLOPs 块<br/>模型结构 + 本步输入规模"]
    end
    subgraph C["汇总"]
        M["监控事件<br/>小摘要传输、按 step 汇总"]
        E["EnvironMeterCallback<br/>基础指标、耗时、每卡 TFLOP/s"]
    end
    subgraph D["输出"]
        L["LoggingCallback<br/>进度、ETA、基础指标"]
        J["独立 timing 日志"]
        O["MonitorSession / OutputWriter<br/>监控行、JSONL、可选 TB / W&B"]
    end
    S --> R & F
    R --> M
    T --> H
    H -- "step 耗时" --> E
    H -- "启动 / 保存耗时" --> J
    F --> E
    E --> L
    M --> O
    L -- "基础事件 + 日志步完成通知" --> O
    style A fill:#e8f1ff,stroke:#3975bd,color:#162d4a
    style B fill:#e8f5eb,stroke:#3b8751,color:#173d25
    style C fill:#f1eafb,stroke:#8354ad,color:#39204f
    style D fill:#fff1df,stroke:#bb792b,color:#573510
```

| 本方案改动 | 内容 |
| --- | --- |
| 新增 | MonitorSession、数据/EP recorder、小摘要传输、结构化输出 |
| 扩展 | LoggingCallback 保留进度和 ETA；EnvironMeterCallback 接入耗时、输入吞吐与每卡 TFLOP/s |
| 删除 / 迁移 | 删除独立 TqdmCallback；顶层 W&B 配置迁入 monitor；数据诊断配置迁入 `monitor.datasets` |
| 保留 | 原有训练指标和设备显存统计；原有 FSDP 检查入口及实现 |

### MonitorSession 的职责

| 职责 | 当前实现 |
| --- | --- |
| 生命周期 | 初始化统一 run_id，登记模型，恢复后打开输出，结束时清理 |
| 采样与归属 | 管理 rank、optimizer step、micro-step 和采样间隔 |
| 计算与汇总 | 直接处理 local loss/norm、Muon norm、EP 摘要；调用数据/EP recorder 和 FLOPs 估算器 |
| 输出协调 | 汇集异步结果，打印 `training metrics`，把事件交给 OutputWriter |

Tensor 采集与输出实现集中在 [runtime/monitor](../hyper_parallel/trainer/runtime/monitor/session.py)；
基础进度行由 LoggingCallback 输出，额外监控行由 MonitorSession 输出。

## YAML

以下为 [MonitorConfig](../hyper_parallel/trainer/config/monitor.py) 的完整默认值；通常只需覆盖要开启的项。
按启动耗时、数据、前向 MoE、loss、梯度、optimizer 的阅读顺序排列，输出配置集中在最后。
YAML 键顺序不控制运行顺序；timing 覆盖整个生命周期，输出也贯穿训练过程。

```yaml
monitor:
  enabled: true
  timing: true
  datasets:
    sampler_steps: 100
    token_distribution: true
    top_n_tokens: 20  # 0 关闭
    packing_stats: true
    packing_boundary_check: true
    log_first_rendered_template: false
    log_level: null  # debug / info / warn；null 跟随全局日志级别
  moe:
    enabled: false
    sampler_steps: 100
    record_distribution: false
    layers: null  # 全部层；例如 [0, 5, 10] 只采集指定层，层号从 0 开始
  local_loss: false
  local_grad_norm: false
  optimizer:
    ns_norm:
      enabled: false
      sampler_steps: 100
  sinks: [console, jsonl]  # 可选 tensorboard、wandb；不默认上传
  output_dir: ./outputs/metrics
  wandb:
    project: hyper-parallel
    mode: online
```

| 配置 | 生效规则 |
| --- | --- |
| `monitor.enabled` | 总开关；关闭后仍保留原有基础日志 |
| `local_loss` / `local_grad_norm` | 布尔开关，跟随外部 `training.logging_steps`，不配置 module |
| 其他 `sampler_steps` | 控制采集间隔；monitor 不另设 `logging_steps` |
| rank | 持有数据的 rank 参与采集；无 loss 的 PP stage 不制造 loss |
| `moe.layers` | 原始模型层号；非空、无重复、非负列表，null 表示全部；PP 后不重新编号 |
| EP 层名识别 | 匹配 `layers.N`、`blocks.N`、`h.N`；无法匹配时记录不可用原因 |
| 未选中的 EP 层 | 不分配监控计数、不做监控规约/D2H/输出；训练路由与通信照常 |
| `sinks` 包含 `wandb` | 才启动 W&B；默认 `[console, jsonl]` 不上传 |

## 输出与 rank

### 一步训练输出到哪里

```mermaid
%%{init: {"themeVariables": {"fontSize": "20px"}}}%%
flowchart TB
    subgraph A["训练线程：各 rank"]
        T["采集当前 step 的小摘要"]
        P["SummaryTransfer<br/>异步 D2H，event 就绪后读 CPU"]
        E["MonitorSession<br/>保留原 step，生成事件"]
        T --> P --> E
    end
    subgraph B["输出"]
        J["各 rank JSONL<br/>完整事件与明细"]
        C["rank0 控制台<br/>监控汇总行"]
        W["rank0 输出线程<br/>可选 TensorBoard / W&B"]
    end
    E --> J
    E -- "本步汇总到齐" --> C
    E -- "CPU 事件入队" --> W
    style A fill:#f1eafb,stroke:#8354ad,color:#39204f
    style B fill:#fff1df,stroke:#bb792b,color:#573510
```

CPU 数据统计和耗时事件直接生成 CPU 事件，不经过 D2H。

| 输出 | 谁输出 | 内容与规则 |
| --- | --- | --- |
| 基础行 | global rank0，LoggingCallback | 进度、ETA、基础指标；每个日志步最多一行 |
| `training metrics` | global rank0，MonitorSession | 本步 local loss/norm、逐层 EP、数据标量、Muon NS；每个日志步最多一行 |
| 启动 / 保存耗时 | 各 rank，独立 Timers | 直接打印 `timing: rank=… step=… phase=… duration_seconds=… outcome=…`，跟随全局日志级别 |
| JSONL | 各 rank | 本 rank 的事件与明细；基础 `train_step` 事件仅 rank0 |
| TensorBoard / W&B | global rank0 | 只发送 rank0 已持有的数据，不额外汇集其他 rank 的 local 明细 |

控制台受 `console` sink 控制。以下为格式示例，省略其他指标：

```text
Training:  15%|###                 | 3/20 [ETA 02:50] | step=3 epoch=0 training/total_loss=10.5977
training metrics: step=3 rank=0 moe/max_vio=0.24 training/grad_norm_local_post_reduce_pre_clip=18.2 training/local_foundation_loss=10.5977
```

| 日志行为 | 说明 |
| --- | --- |
| 进度与 ETA | 复用 tqdm 格式化，不注册独立刷新条；无 tqdm 或总步数时退回纯指标 |
| ETA 计算 | 按本次启动后完成的步数与墙钟估算；续训重新计时；无速度时 `ETA ?`，完成时 `ETA 00:00` |
| ETA 的间隔 | 保存、评估等时间会影响估算 |
| 异步到达 | 可能晚于后续基础行，仍标原 step；不为打印额外同步设备 |
| 未采样 / 无数据 | 不复用旧值；无数据时输出 `status=no_collected_metrics` |
| 字段身份 | EP 保留层名，NS 保留 call 编号；rank0 的 local 值不代表全局值 |

### JSONL 结构

```text
<output_dir>/<run_id>/
├── rank_0.jsonl
├── rank_1.jsonl
…
└── rank_N.jsonl
```

| 字段 / 内容 | 含义 |
| --- | --- |
| 公共字段 | `schema_version/run_id/event/rank/step`；rank 为 global rank |
| micro loss | 另带 `micro_step`；记录原始 loss 和有效 token 数 |
| 详细数据 | expert 向量、Top-N、直方图、参数归属及不可用原因 |
| 异步记录 | 按 step / micro_step / module 对齐，不按文件行序判断训练顺序 |

以下省略部分公共字段，结构化输出不含进度条文本：

```jsonl
{"event":"train_step","rank":0,"step":3,"epoch":0,"metrics":{"training/total_loss":10.5977}}
{"event":"local_micro_loss","rank":0,"step":3,"micro_step":0,"name":"foundation_loss","values":[10.6,1600]}
```

实际日志、JSONL、W&B 标量和 Table 的逐项对照见 [验证报告](trainer_monitor_validation.md)。

## 旧配置迁移

顶层 `debug` 仅保留原有 FSDP 检查开关；数据诊断迁入 monitor。顶层 `wandb` 及其配置类已删除，
表中已迁移或删除的旧 YAML/CLI 键会报未知配置错误。

| 原配置 | 当前入口 |
| --- | --- |
| `debug.log_first_rendered_template` | `monitor.datasets.log_first_rendered_template` |
| `debug.check_dataset` | `monitor.datasets.log_level` |
| `debug.check_fsdp_runtime` | 保留原有入口 |
| `debug.check_nan_inf` | 删除：原来没有实际调用，不代表曾提供 NaN/Inf 检查 |
| `wandb.enabled/project/entity` | `monitor.sinks` 中添加 `wandb`；`monitor.wandb.project`；环境变量 `WANDB_ENTITY` |
| `monitor.mfu` | 删除；实际每卡 TFLOP/s 使用既有 `training.log_tflops` 开关 |

数据日志受 `monitor.enabled` 控制；原有 FSDP 检查独立保留，不纳入本次 monitor 验证。

## 采集位置

### 按训练顺序接入

```mermaid
%%{init: {"themeVariables": {"fontSize": "20px"}}}%%
flowchart TB
    A["启动 / 恢复<br/>统一 run_id、登记模型、打开输出"]
    B["begin_step<br/>重置本步状态、确定采样"]
    C["每个 micro：CPU batch → forward<br/>数据统计、EP 路由、local loss"]
    D["backward<br/>仅计时，重计算不重复采集"]
    E["梯度规约后、裁剪前<br/>local grad norm"]
    F["optimizer → scheduler<br/>Muon NS、阶段耗时"]
    G["end_step → log_step<br/>汇总 EP / loss / 数据，输出本步记录"]
    H["结束<br/>排空摘要，关闭输出"]
    A --> B --> C --> D
    D -- "下一个 micro" --> C
    D -- "梯度累积完成" --> E --> F --> G
    G -- "下一步" --> B
    G --> H
    classDef life fill:#e8f1ff,stroke:#3975bd,color:#162d4a
    classDef collect fill:#e8f5eb,stroke:#3b8751,color:#173d25
    classDef summary fill:#f1eafb,stroke:#8354ad,color:#39204f
    class A,B,D,H life
    class C,E,F collect
    class G summary
```

### 显式采集点

| 功能 | 接入位置 | 口径与限制 |
| --- | --- | --- |
| Local/micro loss | `BaseTrainer.postforward`，全局加权前 | 原始 micro 均值；step 用有效 token 加权；零分母不可用 |
| Local grad norm | `clip_grad_norm_`，Partial 规约后、裁剪前 | 复用 norm 输入视图；每 rank 一个 L2，覆盖本地全部有梯度的可训练参数，包含 expert；没有新增规约 |
| 不启用裁剪时的 local norm | `BaseTrainer.clip_grad_norm` | 读取已有 main_grad/grad；未完成 Partial 的值不冒充 post-reduce |
| EP | GroupedExperts 普通/Mega/MoonEP 的 `forward`；`ep_routed_forward/dispatch` 共用的 `_plan_routed_slots` | `ExpertLoadRecorder` 固定注册 `monitor.moe.layers` 选中的层（默认全部）；真实 forward 计数，backward 重计算不计数 |
| Muon NS | `Muon._compute_batched_ns_outputs_for_tensors` | NS 后、学习率/RMS 缩放前的矩阵 Frobenius norm；保留 parameter、transform、call 与 matrix 范围 |
| 数据 | 通用 get-batch 的 CPU 源 batch、CP 切片和 H2D 前 | 本 rank 的原始源数据分布；精确 step Top-N，先合并全部 micro 计数再取 Top-N |
| 分块耗时 | 具名 `timers(name).start()` / `.stop()` | 主机墙钟，非 kernel 执行时间；不新增逐块设备同步 |
| FLOPs | 初始化时的标准块清单 | Linear/attention/FFN/router/shared expert/LM head 组合；逐步只更新输入几何 |

### 接口与实现边界

| 项目 | 当前约定 |
| --- | --- |
| Trainer 计时入口 | `timers = get_timers()`；显式 `start()` / `stop()`，不改变 Tensor 采集状态 |
| 组件内部计时 | `timers = get_timers()` 获取进程内独立计时器；不依赖 Tensor 接收者，运行时未启用计时时为空操作 |
| Tensor 采集入口 | 构建时给 batch runtime、所选 MoE 层和 Muon 挂载 `statistics_callback`；梯度裁剪显式传入 `gradient_callback`，没有隐式接收者 |
| 重计算 | micro-step 开始允许 EP 采集，`postforward` 进入 loss 处理前关闭；backward 重计算不计数，同一模块在真实 forward 中多次调用仍全部计数 |
| Hook | 常规采集采用显式调用；新模型若使用 hook，需验证次数、重计算去重、编译兼容及开销 |
| 接口位置 | Tensor 上报在 [monitor/interface.py](../hyper_parallel/trainer/runtime/monitor/interface.py)，计时在 [runtime/timers.py](../hyper_parallel/trainer/runtime/timers.py)；均不加载 Trainer 的模型、数据和分布式运行时 |
| Tensor 生命周期 | 模型/优化器只借出当前 tensor；训练线程生成小摘要，D2H 仅持有独立摘要存储 |
| 异步读取 | event 就绪后读取 CPU 缓冲；通信仍在训练线程按固定层序执行 |
| 传输容量 | 最多 32 个待处理摘要，每个最多 65,536 元素；溢出计入 `monitor/dropped_summaries` |
| EP 提交 | 合并所有层后提交，避免逐层占传输槽；关闭或未采样时不创建计数 tensor |
| 开销验收 | 保持训练数值不变；性能与显存按开关对照实测 |

## 数据与 EP 的解释

### 数据：先看源 batch，再进入 CP / H2D

```mermaid
%%{init: {"themeVariables": {"fontSize": "20px"}}}%%
flowchart TB
    A["CPU 源 batch<br/>input / labels / mask / packing metadata"]
    B["DatasetStatsRecorder<br/>逐 micro 计数，step 内合并"]
    C["CP 切片 → H2D → 模型<br/>监控专用 metadata 不进入设备"]
    D["step 统计<br/>长度、Top-N、segment、边界检查"]
    E["标量 → 监控行<br/>完整分布 / 错误 / unavailable → JSONL"]
    A --> C
    A --> B --> D --> E
    classDef life fill:#e8f1ff,stroke:#3975bd,color:#162d4a
    classDef collect fill:#e8f5eb,stroke:#3b8751,color:#173d25
    classDef output fill:#fff1df,stroke:#bb792b,color:#573510
    class A,C life
    class B,D collect
    class E output
```

| 数据项 | 口径与边界 |
| --- | --- |
| 数量 / 速率 | `data/*` 表示数量；`performance/*` 表示速率或耗时 |
| 有效监督 token | `step_tokens/consumed_tokens`；遵循 causal shift、IGNORE_INDEX、loss_mask，以及文本入口的 EOD mask / shifted-label 策略 |
| 输入 token | `step_input_tokens`，包含参与计算但不参与监督的 prompt；当前无累计 input token 字段 |
| 长度分布 | 输入 / 监督长度的直方图和分位数 |
| Top-N | 先合并本 step 全部 micro 的计数，再取 Top-N；保存 token ID、count、fraction |
| Packing 分布 | segment 长度与填充率；没有 padding mask 时标记不可用，不猜测 pad/eos ID |
| Packing 来源 | TextPackingCollator 保留源样本结束位置和末尾 label 的小型 CPU metadata |
| 边界检查 | 核对打包前后边界与 target 保持关系；预移位段尾允许保留本样本 EOS target，padding 单独检查 |
| 检查范围 | 使用已有 offsets、位置和监督 metadata；不新建 S×S mask，不验证原始标签或 attention kernel 正确性 |
| 缺少信息 | metadata 缺失、位置未生成或策略不支持时写 `unavailable`；缺来源时标记 `packing_target_provenance` |

### EP：统计 token → expert 的分配次数

```mermaid
%%{init: {"themeVariables": {"fontSize": "20px"}}}%%
flowchart TB
    subgraph A["两个显式接入路径"]
        G["GroupedExperts forward<br/>普通 / Mega / MoonEP<br/>Qwen3.6 当前配方"]
        R["ep_routed_forward / dispatch<br/>共用 _plan_routed_slots<br/>路由及容量筛选后索引"]
    end
    subgraph B["统计与规约"]
        L["ExpertLoadRecorder<br/>按层记录本地 expert assignment 数"]
        P["DP + CP 求和<br/>sequence-parallel TP 再求和"]
        S["逐层摘要<br/>max、mean、max_vio、空 expert、drop"]
        L --> P --> S
    end
    O["监控行：逐层摘要<br/>JSONL：摘要 + 可选局部 / 聚合向量"]
    G --> L
    R --> L
    S --> O
    style A fill:#e8f5eb,stroke:#3b8751,color:#173d25
    style B fill:#f1eafb,stroke:#8354ad,color:#39204f
    style O fill:#fff1df,stroke:#bb792b,color:#573510
```

| EP 项目 | 口径与边界 |
| --- | --- |
| Load | top-k assignment 次数；一个 token 选 8 个 expert 就计 8 次分配 |
| `max_vio` | 每层独立 token 域的 `max/mean - 1`；`moe/max_vio` 取当前 PP stage 已观测选中层的最大值 |
| GroupedExperts | 当前 dropless：attempted=accepted、drop=0；统计逻辑 expert，不能推断 MoonEP 物理副本负载 |
| `_plan_routed_slots` | `distributed/expert_parallel/experts.py` 中的路由准备函数；从容量筛选后的 dispatch indices 统计 accepted，drop=attempted−accepted |
| Qwen3.6 当前配方 | 走 GroupedExperts，不读取另一条路径的 `HP_EP_CAPACITY_FACTOR` |
| TP 副本 | sequence-parallel TP 分片参与求和；重复副本不重复累加 |
| Adapter 合约 | 每层向量按完整全局 expert ID 排列；其他 dispatcher、分片向量或副本关系需适配 |
| 未采集范围 | 物理 dispatch padding 槽位；不能由 assignment 数推算 kernel 填充量 |
| 无观测 | 已注册层无实际 observation 时标记 unavailable，不填零负载 |

## 分块耗时

### 显式 start / stop

采用 [Megatron 的具名 timer 调用形式](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/timers.py)，
每个计时段只保留开始和结束；开关由 timer 统一处理，调用处不增加条件分支。
`monitor.enabled && monitor.timing` 在 Trainer 初始化时配置计时器；计时不依赖 Tensor 采集或输出 sinks。

```python
timers = get_timers()
timers("model_build").start()
model = model_config.build(...)
timers("model_build").stop()
```

| 职责 | 行为 |
| --- | --- |
| `timers(name)` | 返回同一个具名计时器；关闭计时时返回空操作计时器 |
| `start()` / `stop()` | 测量主机墙钟；同一步多次 micro 调用累加，不新增设备同步或 barrier |
| 所有权 | [runtime/timers.py](../hyper_parallel/trainer/runtime/timers.py) 独立管理耗时；Trainer 初始化一次，各组件直接获取；不由 MonitorSession 管理 |
| 输出 | step 内合入 `timing/host/*`；启动、加载和保存直接打印 `timing:` 日志，不再生成独立 JSONL 事件 |
| 异常 | 由原训练流程处理；未执行 stop 的区间不输出耗时；重试时 start 重新计时，新 step 开始时清空累计值 |

### 计时范围

| 阶段 | 覆盖内容 | 解释 |
| --- | --- | --- |
| 启动 | 默认进程组、子组、组网、权重加载、tokenizer/processor、transform、dataset/dataloader | 直接 `timing:` 日志，包含 rank 和 step |
| Step | 取数等待、H2D 提交、forward/backward、梯度准备/裁剪、optimizer、scheduler | 合入基础行的 `timing/host/*` |
| 嵌套阶段 | `get_batch` 含内部等待/传输 | 不能把嵌套耗时相加当 step 耗时 |
| 计时口径 | 主机墙钟，不逐块同步设备 | 不等于 kernel 执行时间 |
| 多 worker 数据处理 | 主进程取数等待可见，worker transform/collate 未独立计时 | 等待时间不能解释为 worker 计算时间 |

### 权重与 checkpoint 操作的计时边界

```mermaid
%%{init: {"themeVariables": {"fontSize": "20px"}}}%%
flowchart TB
    subgraph A["训练期间保存"]
        S["保存请求"]
        D["同步 checkpoint_save<br/>或 HF weights_save"]
        U["异步 checkpoint_submit<br/>提交返回后训练继续"]
        P["checkpoint_persist<br/>从提交到 future 完成"]
        W["checkpoint_wait<br/>调用方实际等待区间"]
        S --> D
        S --> U --> P
        U -. "需要等待时" .-> W
    end
    subgraph B["Checkpoint 加载计时"]
        R["开始加载"]
        O["加载完成<br/>记录 checkpoint_restore 耗时"]
        R --> O
    end
    style A fill:#e8f1ff,stroke:#3975bd,color:#162d4a
    style B fill:#fff1df,stroke:#bb792b,color:#573510
```

| 计时项 | 记录内容 |
| --- | --- |
| `weights_save` | 完整 HF 权重导出、资产写入及完成 barrier |
| `checkpoint_save` | 同步 DCP 保存调用时长 |
| `checkpoint_submit` | 异步提交到返回的时长 |
| `checkpoint_persist` | 提交到 persist future 完成；保留提交 step 和成功/失败状态 |
| `checkpoint_wait` | 调用方等待尚未完成保存的时长，与 persist 可能重叠 |
| `checkpoint_restore` | Checkpoint 加载调用时长 |

## WandB / TensorBoard

不默认启用。需要相应渠道时安装可选依赖，并显式添加 sink：

```bash
pip install wandb tensorboard
```

```yaml
monitor:
  sinks: [console, jsonl, wandb, tensorboard]
  wandb:
    project: hyper-parallel
    mode: offline  # 本地 SDK run；改成 online 才上传
```

| 内容 | W&B / TensorBoard 行为 |
| --- | --- |
| 标量 | Python 数值直接传 SDK，不解析终端字符串；W&B 用 `global_step`，TB 用相同训练 step |
| Rank-local key | 附带 rank/module，避免混成同一曲线 |
| W&B Table | Top-N 和 expert 分布带 step/rank/module；与同事件标量合并为一次 `run.log()` |
| JSONL 专属明细 | micro loss、完整 FLOPs 块、不可用原因，不额外生成 payload Table |
| 离线上传 | SDK 原生目录可用 `wandb sync <offline-run-directory>`；JSONL 不是 SDK 离线 run |
| 归属 / 续训 | 外部 `WANDB_ENTITY`；恢复后使用同一 run ID 和 SDK resume |
| SDK 加载 | 仅启用对应 sink 时导入 |

| 输出边界 | 处理方式 |
| --- | --- |
| 远端队列 | 最多 256 条 CPU 事件，与设备摘要传输的 32 槽队列不同 |
| 队列满 | 显式计数，本地 JSONL 保留，不无限重试 |
| Sink 故障 | 独立处理；W&B 故障不跳过 TB 写入/关闭；同一 sink 重复故障只首次告警 |
| 退出 | 等待输出线程有上限 |
| 可写目录 | 按需外部设置 `WANDB_DIR`、`WANDB_DATA_DIR`、`WANDB_CACHE_DIR`、`WANDB_CONFIG_DIR` |
| 性能 | 全量逐层 Table 增加 CPU/SDK 工作；成本随采样频次、层数、Top-N 变化 |
| 已验证路径 | offline 原生 run、标量和 Table 回读；在线上传及断网恢复未测，详见验证报告 |

## 实际每卡 TFLOP/s

```mermaid
%%{init: {"themeVariables": {"fontSize": "20px"}}}%%
flowchart TB
    A["初始化：模型 metadata<br/>建立标准计算块清单"]
    B["每步：输入 token 数<br/>实际 segment 长度平方和"]
    C["各块 FLOPs → F_step<br/>检查模型覆盖是否完整"]
    D["除以实测 step 秒数<br/>设备数 × 10¹²"]
    E["performance/tflops_per_device<br/>flops_coverage 写入 JSONL"]
    A --> C
    B --> C --> D --> E
    classDef collect fill:#e8f5eb,stroke:#3b8751,color:#173d25
    classDef summary fill:#f1eafb,stroke:#8354ad,color:#39204f
    classDef output fill:#fff1df,stroke:#bb792b,color:#573510
    class A,B collect
    class C,D summary
    class E output
```

| 项目 | 计算口径 |
| --- | --- |
| 开关 | `training.log_tflops: true`；monitor 关闭时沿用原有估算，不产生 monitor coverage |
| 标准训练块 | forward × 3；causal attention 三角近似，按 segment 长度平方和计算 |
| 输入范围 | 包含不参与监督的 prompt；router、routed top-k、shared expert、LM head 分项计入 |
| 分子不包含 | 重计算、通信、optimizer、norm/激活/RoPE 的工作 |
| 模型扩展 | 可声明 `monitor_flops_blocks`；唯一块名表示逻辑调用，`backward_multiplier` 声明梯度路径；冻结/LoRA 不能统一乘 3 |
| 默认覆盖 | 标准 / output-gated attention、GDN、gated FFN、routed/shared MoE |
| 待适配结构 | MLA、视觉额外计算和未知结构；缺块时不输出部分模型的 TFLOP/s |
| 接入方式 | 初始化读 metadata，不增加逐次 forward hook，也不需要设备峰值配置 |

### GDN 分块公式

记 `T` 为全局输入 token 数，`H` 为 hidden size，`q=Hk×D`、`v=Hv×D`，Hk/Hv 为 key/value head 数，
D 为相等的 key/value head dimension，C 为 causal convolution kernel size。每层 forward FLOPs 为：

| 块 | Forward FLOPs |
| --- | --- |
| QKV projection | `2×T×H×(2q+v)` |
| Z projection | `2×T×H×v` |
| Beta / alpha projections | 各 `2×T×H×Hv` |
| Depthwise causal convolution | `2×T×C×(2q+v)` |
| Gated delta-rule core | `8×T×Hv×D²` |
| Output projection | `2×T×v×H` |

| GDN / Qwen3.6 细节 | 约定 |
| --- | --- |
| 训练计算量 | 上表各项乘 3；core 使用 Q/K 重复后的 value head 数，卷积使用重复前 QKV 通道数 |
| Core 来源 | [Megatron Bridge 标准估算](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/src/megatron/bridge/training/utils/flop_utils.py) |
| Core 排除项 | chunk/WY/三角求解、尾块 padding、重计算的额外 kernel 工作 |
| Qwen3.6 纯文本 | 覆盖 GDN、output-gated attention、routed/shared MoE；只计实际执行模块，配置含 MTP 不等于执行 MTP |

### 设备归一化

```text
TFLOP/s/device = F_step / (step_seconds × device_count × 10¹²)
```

这里的“实际”指使用本步输入规模和实测耗时；FLOPs 来自模型标准块估算。
结果是全模型计算量按设备数平均后的吞吐，不是逐卡硬件计数器读数，也不是理论峰值利用率。

## 验收要求

仓库保留三类监控单测，分别验证以下边界：

| 入口 | 验证范围 |
| --- | --- |
| [Monitor session](../tests/ut/trainer/test_monitor_session.py) | 计数/加权、采样、rank/step 归属、packing、异步完成与输出格式；通信和设备完成事件使用 mock |
| [Logging callback](../tests/ut/trainer/test_logging_callback.py) | 日志频次、去重、进度与指标同一行、ETA 和恢复起点 |
| [FLOPs](../tests/ut/trainer/test_monitor_flops.py) | 标准块公式、真实模型形状、packing 几何和不完整覆盖；大模型形状使用 meta，不分配实际权重 |

实机验收按目标训练配方逐项开关对照；结果、样例及对应源码版本统一维护在 [验证报告](trainer_monitor_validation.md)。

| 验收模块 | 实机检查 |
| --- | --- |
| 训练数值 | 开关前后 loss、梯度、权重一致 |
| 各项输出 | 日志字段、JSONL 事件及 rank/step 对齐；分布可复算摘要 |
| 设备行为 | 异步结果到齐后读取；采集、通信和重计算次数符合预期 |
| 性能 / 显存 | 单开及组合对照，分别记录 recorder 与 sink 成本 |
| 保存 / 加载耗时 | 同步保存、异步提交与完成、等待、HF 导出、checkpoint 加载的计时边界和事件归属 |
