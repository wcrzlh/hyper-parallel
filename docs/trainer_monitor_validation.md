# Trainer monitor 自验报告

对应 [使用说明](trainer_monitor_usage.md) 和 [诊断说明](trainer_monitor_diagnostics.md)。
实机对照记录：**2026-12-03，30 组 × 八卡 × 5 steps**；历史 20-step 与保存/恢复证据单独注明。
当前代码保留原有 `debug.check_fsdp_runtime`（默认 `false`）及关联实现；这条检查线不纳入 monitor 验证。
上述实机记录对应当时的源码快照。之后的接口迁移、具名 timer 重构、ETA 恢复、FLOPs 标识删除及测试精简，
按第 5 节报告当前回归范围；八卡矩阵尚未按这些后续调整重跑。

## 1. 整体验证结论

**30 组均完成 5 steps；loss、foundation loss、全局 grad norm、lr、样本数和有效 token 数逐步与关闭组一致。**
开启各项后的事件数量、rank/step、local loss 加权、EP 计数、数据统计和 SDK 文件均完成对账，W&B 原生 history 的标量、Table 引用与文件哈希也已核验。
全开四个 sinks 的完整 step2–5 平均耗时为 **4.934 s**，关闭组为 **3.475 s**，增加 **41.99%**；
相邻进度行平均间隔从 **3.474 s** 增至 **4.927 s**（**+41.84%**），包含前一条进度输出之后的日志工作。
单开与全开中相同步骤/rank/module 的 loss、local norm、EP、数据统计和 FLOPs 块逐值一致。
单项与各输出渠道的实测差异见第 4 节。这里报告 5-step 短跑观察值，不把小幅正负差异当作稳定性能结论。

- 保留实际每卡 TFLOP/s，由 `training.log_tflops` 控制；不再输出 MFU、设备峰值配置或 `unavailable_peak`。
- 数据、local loss/norm、EP、TFLOP/s 的输出符合当前采集口径；所有 rank 正常关闭，摘要与远端记录丢弃数为 0。
- W&B 的 offline 原生 run、Table 文件和 **2026-12-04 在线回放**均完成核对；线上 5 steps、835 个标量点与源记录一致，205 份表格文件齐全，截图与字段说明见第 2.3 节。TensorBoard 验证实际 event 文件。
- 主配方是 AdamW，NS 开关验证的是明确的 unavailable 提示；实际 Muon NS 和 checkpoint 沿用历史小模型功能证据，独立开销仍未测。

**运行环境**

| 项目 | 配置 |
| --- | --- |
| 设备 | 8 × Ascend 910B3 |
| Python 环境 | 从 `trainer_tp` 派生的独立 venv |
| CANN | 9.1.0 |
| PyTorch | 2.9.0 |
| torch_npu | 2.9.0.post6 |
| Transformers | 5.13.0 |

**模型与数据**

| 项目 | 配置 |
| --- | --- |
| 模型 | Qwen3.6-35B-A3B |
| 验证规模 | **20 层权重视图**：15 层 GDN + 5 层 full-attention |
| MoE | 256 experts，top-k 8 |
| Trainer | TextTrainer |
| 数据集 | decif-30k |
| 序列长度上限 | 4096 |

**训练配置**

| 项目 | 配置 |
| --- | --- |
| Batch | global batch 8，micro batch 1，每 step 两个 micro-batch |
| 精度 | BF16 |
| 激活重计算 | full AC |
| 并行配置 | EP2 / CP2 / FSDP8；expert EDP4；TP1 / PP1 |
| 反向预取 | 1 |
| 优化器 | AdamW |
| 随机与数据对照 | seed 42；各组保持相同的确定性设置和数据配方 |
| 日志频次 | `training.logging_steps=1` |
| 保存 | 本轮关闭 checkpoint 和 HF 权重保存 |

**监控实验配置**

| 场景 | 配置 |
| --- | --- |
| 单项实验 | 从最小采集配置开始，逐项开启；具体差异见第 4 节 |
| 全开组合 | 全部 recorder、Top-20 token、首个渲染模板、完整 EP 分布 |
| 全开采样 | 采样间隔为 1，EP 采集全部层 |
| 数据日志级别 | 跟随全局日志级别 |

**验收范围：** 上述结果覆盖该 20 层配方；完整 40 层、多机/GPU、其他 TP/PP 配置及长期训练需单独验收。

## 2. 整体开启后，日志实际多了什么

**当前进度行包含剩余训练时间 `ETA`。** 格式如下，与已通过的 CPU 回调计时单测一致：

```text
Training:  15%|###                 | 3/20 [ETA 02:50] | step=3 epoch=0 training/total_loss=2.5
```

该样例使用受控计时：本次启动后 30 秒完成 3 步，剩余 17 步预计耗时 170 秒，即 `02:50`。
续训只按恢复后完成的步数估算；没有有效速度时显示 `ETA ?`，完成时显示 `ETA 00:00`。
这是当前格式的回调验证样例；下面保留八卡实跑原始日志及其数值。

**八卡归档日志（ETA 恢复前）：** 以下为本轮 `all_sinks` 的 step5 摘录，去掉 logger 前缀并省略其他字段；数值来自原记录。
验收入口把基础日志浮点格式改为 17 位有效数字，并在外层记录调用时长和加载路径；没有修改模型或训练算法。正常训练仍按现有简短格式输出。

关闭时保留基础进度行：

```text
Training: 100%|####################| 5/5 | step=5 epoch=0 ... performance/step_time=3.37359762 training/total_loss=9.32459068
```

全开时，基础行增加计时、输入 token/吞吐和实际每卡 TFLOP/s，另有一行 monitor 汇总：

```text
Training: 100%|####################| 5/5 | step=5 epoch=0 ... data/step_tokens=3143 performance/step_time=4.64624834 performance/tflops_per_device=1.17667232 training/total_loss=9.32459068
training metrics: step=5 rank=0 ... data/local/packing_checks=2 data/local/valid_tokens=728 ... training/grad_norm_local_post_reduce_pre_clip=15.7152243 training/local_foundation_loss=8.99672285
```

- **控制台**：monitor 开启且包含 console 的用例恰好 5 条基础行 + 5 条 `training metrics`，只有 global rank0 打印；只开 JSONL 时没有这两类终端行。
  全层 EP 汇总最长 **8,526 字符**，虽然符合每 step 一行，阅读成本仍高。
- **JSONL**：8 个 rank 文件，共享 run_id；保存 micro loss、局部梯度、每层 expert 分布、数据直方图/Top-N、启动耗时、FLOPs 块、不可用原因及关闭状态。
- **TensorBoard**：5 个 loss 点，step 和值与 JSONL 一致；**W&B offline**：200 张 expert 表 + 5 张 token 表，逐项与 rank0 JSONL 一致。
  标量命名与分布 Table 的格式如下；远端输出只发送 rank0，各 rank 明细查看 JSONL。

### 2.1 JSONL 文件结构和实际样例

```text
all_sinks/metrics/4047305209d8495dac24e80d00dc4513/
├── rank_0.jsonl
├── rank_1.jsonl
…
└── rank_7.jsonl
```

公共字段为 `schema_version/run_id/rank/event/step`；rank 为 global rank，step 为采集时的 optimizer step。
异步到达可能改变行顺序，按 step/micro_step/module 对齐。下面为 rank0 step5 的完整原记录：

```jsonl
{"schema_version":1,"run_id":"4047305209d8495dac24e80d00dc4513","rank":0,"event":"local_micro_loss","step":5,"name":"foundation_loss","micro_step":0,"values":[7.09375,38.0]}
{"schema_version":1,"run_id":"4047305209d8495dac24e80d00dc4513","rank":0,"event":"local_micro_loss","step":5,"name":"foundation_loss","micro_step":1,"values":[9.3125,229.0]}
{"schema_version":1,"run_id":"4047305209d8495dac24e80d00dc4513","rank":0,"event":"local_step_loss","step":5,"name":"foundation_loss","loss":8.996722846441948,"tokens":267.0,"metrics":{"training/local_foundation_loss":8.996722846441948}}
```

两个 micro 按有效 token 加权：`(7.09375×38.0 + 9.3125×229.0) / 267.0 = 8.996722846441948`。
全局 loss 为 9.324590682983398，local loss 不要求与之相等；对账脚本另用全部 rank 的 token 权重复算全局值。

其余事件摘录如下：省去公共版本字段及当前已删除的 FLOPs `formula` 标识；Top-N 和 expert 向量只展示前几项，FLOPs 只展示一个块，完整文件没有截断。

```jsonl
{"event":"datasets","rank":0,"step":5,"scope":"rank_source_before_cp","counts":{"rows":2,"slots":926,"input_tokens":926,"valid_tokens":728,"target_slots":926,"packing_checks":2,"segments":4},"input_lengths":{"min":232,"max":694,"mean":463.0,"histogram":[[232,1],[694,1]],"p50":232,"p90":694,"p99":694},"padding_fraction":null,"packing_failures":[],"unavailable":["attention_kernel_validation","packing_positions","padding_mask"],"top_tokens":[{"token_id":198,"count":49,"fraction":0.052915766738660906},{"token_id":11,"count":36,"fraction":0.038876889848812095}]}
{"event":"expert_load_local","rank":0,"step":5,"scope":"rank","module":"model.layers.9.mlp.experts","values":[5.0,3.0,35.0]}
{"event":"expert_load","rank":0,"step":5,"scope":"dp_cp_and_sequence_tp","module":"model.layers.9.mlp.experts","summary":{"max":1090.0,"mean":128.5625,"max_vio":7.478366553232863,"empty_expert_fraction":0.03515625,"accepted_assignments":32912.0,"attempted_assignments":32912.0,"dropped_assignments":0.0},"counts":[56.0,13.0,246.0]}
{"event":"local_grad_norm","rank":0,"step":5,"stage":"post_reduce_pre_clip","parameter_count":348,"values":[15.715224266052246]}
{"event":"flops_coverage","rank":0,"step":5,"complete":true,"blocks":{"layers.0.linear_attn.in_proj_qkv":414128799744.0}}
{"event":"unavailable","rank":0,"step":1,"metric":"ns_norm","reason":"no instrumented Muon NS call on this rank"}
{"event":"monitor_closed","rank":0,"step":5,"dropped_summaries":0,"dropped_remote_records":0}
```

核对依据：长度直方图加权和等于本地 token 数；Top-N 的 fraction=count/input_tokens；
expert 向量 256 项，max/mean/空 expert 比例可复算，各 rank 局部向量求和等于聚合向量；
local norm 的 stage 为 post_reduce_pre_clip；FLOPs 有 291 块且 complete=true；关闭时两个 dropped 计数均为 0。

### 2.2 W&B 实际格式

原生 offline run 位于 `all_sinks/wandb/wandb/`，保存 `.wandb` 文件及 `files/media/table/`。
**以下标量已从实际 `.wandb` 二进制 history 读回，并与 JSONL 逐值核对。**
本组核对 835 个标量点、1146 个 CRC 分块，
以及 205 个 Table 引用的文件哈希/行列数，全部一致。
读取器按 [W&B 原生格式](https://github.com/wandb/wandb/blob/main/core/pkg/leveldb/record.go) 校验文件头和分块，
再用本机安装 SDK 的 protobuf 解码；详细结果见 `wandb-readback-verification.json`。

| W&B key | step5 值 | JSONL 来源 |
| --- | --- | --- |
| `training/total_loss` | 9.324590682983398 | train_step.metrics |
| `training/local_foundation_loss/rank_0/all` | 8.996722846441948 | local_step_loss.metrics |
| `training/grad_norm_local_post_reduce_pre_clip/rank_0/all` | 15.715224266052246 | local_grad_norm.metrics |
| `moe/model.layers.9.mlp.experts/max_vio/rank_0/model.layers.9.mlp.experts` | 7.478366553232863 | expert_load.metrics |

每个事件单独调用 run.log，使用 `global_step=5` 对齐训练步；SDK 内部 `_step` 不能当作训练 step。
micro loss 明细、完整 FLOPs 块和 unavailable 原因保留在 JSONL，不作为数值曲线上传。

**以下 Table 行直接取自实际文件，并已与 JSONL 逐项对账。** Token Table 的 key 为 `data/top_tokens_rank_0`，每张 20 行，前三行为：

| step | token_id | count | fraction |
| --- | --- | --- | --- |
| 5 | 198 | 49 | 0.052915766738660906 |
| 5 | 11 | 36 | 0.038876889848812095 |
| 5 | 279 | 30 | 0.032397408207343416 |

Expert Table 的 key 为 `moe/local_distribution_rank_0` 和 `moe/distribution_rank_0`，每张 256 行；module 位于列中。
下面展示 expert0 和本层最大负载 expert204：

| Table | step | scope | module | expert_id | assignments |
| --- | --- | --- | --- | --- | --- |
| local_distribution_rank_0 | 5 | rank | model.layers.9.mlp.experts | 0 | 5.0 |
| local_distribution_rank_0 | 5 | rank | model.layers.9.mlp.experts | 204 | 63.0 |
| distribution_rank_0 | 5 | dp_cp_and_sequence_tp | model.layers.9.mlp.experts | 0 | 56.0 |
| distribution_rank_0 | 5 | dp_cp_and_sequence_tp | model.layers.9.mlp.experts | 204 | 1090.0 |

对应原文件（路径相对 `all_sinks/`）：

```text
wandb/wandb/offline-run-20261203_120318-4047305209d8495dac24e80d00dc4513/files/media/table/data/top_tokens_rank_0_180_24d06145c9c56902a44f.table.json
wandb/wandb/offline-run-20261203_120318-4047305209d8495dac24e80d00dc4513/files/media/table/moe/local_distribution_rank_0_201_a4dfa93f4dc68de8c2bc.table.json
wandb/wandb/offline-run-20261203_120318-4047305209d8495dac24e80d00dc4513/files/media/table/moe/distribution_rank_0_221_07ec62c75760cddd6387.table.json
```

Top-N 只含部分 token，fraction 总和无需为 1。W&B 没有 rank1–7 的 local 曲线/表，这些数据在各 rank JSONL 中。

### 2.3 W&B 在线验证与页面说明（2026-12-04）

**完整结果：[Qwen3.6 MoE 八卡 5-step 在线 run](https://forge.coreweave.com/wandb/jhwt/hyper-parallel/runs/if21ggv2)。**
本次将 2026-12-03 `all_sinks` 的 rank0 记录通过官方 SDK 回放到线上；训练环境沿用第 1 节，上传环境为本地 `wandb` conda、SDK 0.31.3。
这是已有训练记录的在线展示验证；第 4 节的耗时仍是训练时 offline 输出的测量值。

| 核对项 | 实际结果 |
| --- | --- |
| 服务端状态与记录数 | `finished`；225 条 history，训练步为 1–5 |
| 标量 | 从服务端逐项回读，835 个数值与回放源文件一致 |
| 分布表 | 205 个 Table 引用的行列数与源记录一致，对应文件全部存在；200 份 expert 表 + 5 份 Top-20 表 |
| 表格内容抽查 | 下载核对 3 份：Top-20、局部 expert 分布、聚合 expert 分布，列名和全部行内容一致 |
| Loss 五个点 | `12.701126 → 12.281898 → 10.499103 → 9.034986 → 9.324591` |
| 上传链路 | 新地址 `api.forge.coreweave.com` 曾在创建 run、`file_stream` 和 Table 校验请求返回 403；改用官方兼容地址 `api.wandb.ai` 补传后完成上述回读 |

图中横轴 `global_step` 是训练的 optimizer step；225 次事件写入对应 5 个训练步，不能把 W&B 内部 `_step` 当作训练步。
以下截图由用户从线上页面提供；旁边的数字是当时的面板数，不是训练步数、层数或样本数。

#### 页面分组总览

![W&B 页面分组总览](assets/trainer_monitor_wandb_overall.jpeg)

| 页面分组 | 面板数 | 展示内容 |
| --- | --- | --- |
| `Charts` | 1 | 默认未分组区域；截图未展开，未据此认定具体指标 |
| `data` | 6 | 5 个全局 token/样本计数曲线 + rank0 Top-N 表 |
| `memory` | 2 | rank0 设备累计 allocated/reserved 显存峰值 |
| `moe` | 143 | 20 层 × 7 个负载指标 + 跨层最大 `max_vio` + 局部/聚合两种分布表 |
| `performance` | 4 | step 耗时、有效 token 吞吐、输入 token 吞吐、估算每卡 TFLOP/s |
| `timing` | 9 | 主机侧训练分段耗时，单位秒 |
| `training` | 6 | 全局/局部 loss、全局/局部梯度范数和学习率 |
| `System` | 10 | SDK 自动采集的上传进程所在机器状态；本次在本地回放，不能作为原八卡 Ascend 训练资源数据 |

#### Training：loss、梯度与学习率

![W&B 训练指标](assets/trainer_monitor_wandb_training.jpeg)

| 图中字段 | 含义与范围 | step5 |
| --- | --- | --- |
| `training/total_loss` | Trainer 规约后用于日志的全局总 loss | 9.324590683 |
| `training/foundation_loss` | 全局基础语言模型 loss；此纯文本配方与 total_loss 相同 | 9.324590683 |
| `training/lr` | 当前日志步记录的学习率 | 0.000001 |
| `training/grad_norm` | 梯度裁剪入口返回的全局裁剪前范数 | 47.936683655 |
| `training/local_foundation_loss/rank_0/all` | rank0 的 micro loss 按有效 token 加权得到的 step loss，尚未做跨 rank 的 loss 规约 | 8.996722846 |
| `training/grad_norm_local_post_reduce_pre_clip/rank_0/all` | 梯度规约完成、裁剪之前，rank0 本地梯度分片的 L2 范数；不是全局梯度范数 | 15.715224266 |

最后一项保留了历史数据的旧名字；`monitor_dev` 当前字段已改为 `training/local_grad_norm`。
`rank_0/all` 表示 rank0 的整体采集范围，不是 module 筛选。Local loss 与全局 loss、local norm 与全局 norm 不要求相等。

#### Data：训练工作量与 token 榜单

![W&B 数据计数与 Top-N](assets/trainer_monitor_wandb_data.jpeg)

| 图中字段 | 含义与范围 | step5 |
| --- | --- | --- |
| `data/step_tokens` | 本步全局参与 loss 计算的有效监督 token 数，按 Trainer 的 mask/shift 口径统计 | 3143 |
| `data/consumed_tokens` | 截至本步累计的有效监督 token 数 | 12794 |
| `data/step_input_tokens` | 本步全局送入模型的输入 token 数，包含未参与 loss 的 prompt 等输入 | 4114 |
| `data/step_samples` | 本步全局样本计数，按 Trainer batch 口径；packing 时不等于原始文档段数 | 8 |
| `data/consumed_samples` | 截至本步累计的上述样本数 | 40 |
| `data/top_tokens_rank_0` | rank0、CP 切分前的源输入，合并本步 micro-batch 后统计 Top-20 token | token 198：49 次，占 5.2916% |

Top-N 表四列分别为 `step`（训练步）、`token_id`（词表 ID）、`count`（出现次数）、`fraction`（占本地输入 token 的比例）。
本例分母为 rank0 的 926 个源输入 token，`49 / 926 = 0.0529157667`，不能用全局 4114 作分母。
截图用 `runs.summary[...]` 展示最后一次写入的表，因此当前看到 step5；5 个 step 的表版本均已上传，Top-N 占比之和无需为 1。

#### MoE：逐层 expert 分配负载

![W&B MoE 逐层负载](assets/trainer_monitor_wandb_moe.jpeg)

这里的负载单位是 **token→expert 的分配次数**，不是 FLOPs、显存或 expert 执行时长。
top-k=8 时，一个 token 可产生 8 次分配。图中 `model.layers.9.mlp.experts` 是从 0 开始编号的第 9 层，即第 10 个 decoder 层。
以下以该层为例；完整标量名采用 `moe/<层名>/<指标>/rank_0/<层名>`。

| 指标 | 计算方式 / 含义 | step5 |
| --- | --- | --- |
| `mean` | 256 个 expert 分配数的平均值，包含负载为 0 的 expert | 128.5625 |
| `max` | 分配最多的 expert 的计数 | 1090 |
| `max_vio` | `max / mean - 1`；均匀时为 0，本例最大负载约为均值的 8.4784 倍 | 7.478366553 |
| `empty_expert_fraction` | 分配数为 0 的 expert 数 / 256 | 0.03515625，即 9/256 |
| `attempted_assignments` | 采集点记录的尝试分配总数 | 32912 |
| `accepted_assignments` | expert 计数向量之和，即已计入的分配总数；截图本页未展开 | 32912 |
| `dropped_assignments` | `attempted - accepted`；本组为 0 | 0 |
| `moe/max_vio/rank_0/all` | 本步所有已观测层中最大的 `max_vio`，用于先找最偏的层 | 以该步跨层汇总为准 |

这些逐层曲线来自 `scope=dp_cp_and_sequence_tp` 的聚合向量；`rank_0` 后缀标记输出者，不表示只有 rank0 的 token。
聚合时只累加独立 token 域，不能再把这些已聚合曲线按 rank 相加。
当前采集点记录的是源端路由分配；此配方丢弃数为 0，不代表已验证所有 dispatcher 的容量丢弃或物理通信 padding。

| 分布表 | 内容 | 每份表 |
| --- | --- | --- |
| `moe/local_distribution_rank_0` | 当前 rank 源端分配向量，`scope=rank` | 256 行，每行一个 global expert ID |
| `moe/distribution_rank_0` | 聚合后的分配向量，`scope=dp_cp_and_sequence_tp` | 256 行，每行一个 global expert ID |

两类表的列为 `step/scope/module/expert_id/assignments`。20 层 × 5 步 × 2 类 = 200 份 expert 表；
同一表 key 的 summary 只展示最后写入的一层/一步，其他层和步要查看表版本并核对 `module/step`。

#### Performance、memory 与 timing

总览中的这三组截图未展开；下表按已回读的实际字段列出。

| 字段 | 含义 | step5 |
| --- | --- | --- |
| `performance/step_time` | meter 统计的 step 耗时，不包括其计时结束后的全部日志工作 | 4.646248 s |
| `performance/tokens_per_second` | `step_tokens / step_time`，有效监督 token 吞吐 | 676.459752 token/s |
| `performance/input_tokens_per_second` | `step_input_tokens / step_time`，输入 token 吞吐 | 885.445568 token/s |
| `performance/tflops_per_device` | 模型估算 FLOPs / step 耗时 / 设备数 / 10¹² | 1.176672 TFLOP/s |
| `memory/device_max_allocated_gb` | rank0 设备张量分配内存的累计峰值 | 43.242962 |
| `memory/device_max_reserved_gb` | rank0 设备分配器保留内存的累计峰值 | 44.392578 |

内存字段沿用 `_gb` 名字，代码按 1024³ 换算；它们是峰值，不是当步新增内存。
TFLOP/s 保留 2026-12-03 的估算口径；本次核对的是上传数值一致性，未按后续 CP packing 公式修改重新计算。

| `timing/host/` 后缀 | 计时范围 | step5，秒 |
| --- | --- | --- |
| `data_wait` | 等待数据迭代器返回 batch | 0.022738 |
| `batch_h2d_transport` | batching 内部准备并搬运 batch 的主机侧耗时 | 0.000659 |
| `get_batch` | Trainer 调用 get_batch，取得模型输入和 loss 输入 | 0.044750 |
| `h2d_submit` | Trainer 提交输入搬运的主机侧调用 | 0.000088 |
| `forward` | 前向调用 | 2.185204 |
| `backward` | 反向调用 | 2.051293 |
| `gradient_prepare_clip` | 梯度准备与裁剪 | 0.032737 |
| `optimizer` | 优化器更新 | 0.102922 |
| `scheduler` | 学习率调度更新 | 0.000008 |

这些是主机侧计时，阶段可能嵌套，不能简单相加当作 step_time，也不能当作设备 kernel 或通信的精确耗时。

## 3. 逐项输出与验证结果

本节把每个功能的控制台输出和 JSONL 记录放在一起。字段按当前实现列出，样例数值来自第 2 节的实跑记录；
Muon、保存/恢复使用表中注明的 2026-11-29 用例。

- **基础行**：`Training: ... | step=... epoch=...`，包含训练指标、吞吐、step 耗时和 TFLOP/s。
- **监控行**：`training metrics: step=... rank=0 ...`，包含本步采集到的 local loss/norm、EP、数据摘要和 Muon 指标。
- **组件日志**：模板、数据构建、checkpoint 等模块自己的日志，出现在相应操作执行时。
- **JSONL**：公共字段为 `schema_version/run_id/rank/event/step`。下表用 `事件名.字段` 定位记录；
  例如 `datasets.counts.valid_tokens` 表示 `event="datasets"` 那一行中的 `counts.valid_tokens`。

基础行与监控行只由 global rank0 输出，各自每个日志步最多一行；表中的片段合并在这两行中，不会每个指标单独打印一行。
`train_step` 事件只在 rank0 的 JSONL 中；local loss/norm、EP、数据事件保存在各自 rank 的文件中；当前启动耗时直接写日志。
模板和 checkpoint 组件日志不属于这两条 step 汇总行。

2026-12-04 计时拆分后，启动和保存耗时改由独立 timer 直接写日志；step 耗时仍保存在 `train_step.metrics`。下表八卡耗时数值来自拆分前实跑，输出形式按当前实现列出。

### 3.1 启动与数据

下表的数据摘要数值均为 rank0 step5。

| 功能 / 开关 | 日志里打印什么 | JSONL 里保存什么 | 验证结果 |
| --- | --- | --- | --- |
| 启动分块耗时 / `timing` | 独立 timer 输出 `timing: rank=… step=… phase=… duration_seconds=… outcome=…`；模型、数据等组件保留自己的启动日志 | 当前不单独保存启动 timing 事件 | 八卡实测版本每 rank 8 条启动事件；例如 `pretrained_weights_load=4.993505 s`。阶段包括进程组、组网、权重加载、tokenizer/processor、transform、dataset、dataloader |
| 首个模板 / `datasets.log_first_rendered_template` | 组件日志：`First chat-template input messages:`、`First chat-template kwargs:`、`First rendered chat template:` 及内容 | 不保存模板正文，不新增模板事件 | `template` 用例已核对实际渲染日志 |
| 数据日志级别 / `datasets.log_level` | 组件日志：tokenizer 类型、transform、数据文件、数据量、DataLoader/sampler 等构建信息 | 不新增专门的 debug 事件 | `data_debug` 用例实际出现 DEBUG 构建日志 |
| 数据计数 / `datasets.sampler_steps` | 监控行：`data/local/rows=2`、`slots=926`、`input_tokens=926`、`valid_tokens=728`、`target_slots=926`，字段均带 `data/local/` 前缀 | `datasets.counts` 保存上述数量；`scope=rank_source_before_cp` | 每 rank 5 条数据事件；跨 rank 按 CP 副本修正后的总量与基础计数一致 |
| 长度分布 / `datasets.token_distribution` | 监控行：`data/local/input_lengths/`、`data/local/supervised_lengths/` 下的 `min/max/mean/p50/p90/p99`；例如输入均长 `463` | `datasets.input_lengths`、`supervised_lengths` 同时保存这些统计量和完整 `histogram`；输入直方图为 `[[232,1],[694,1]]` | 直方图频数与行数一致，加权和与 input/valid token 数一致 |
| Top-N / `datasets.top_n_tokens` | 不打印 token 榜单明细 | `datasets.top_tokens`：每项含 `token_id/count/fraction`；Top-1 为 `198/49/0.0529157667` | 先合并本步全部 micro，再取 Top-N；排序、计数及分母对账通过 |
| Packing 分布 / `datasets.packing_stats` | 监控行：`data/local/segments=4`、`segments_per_row=2` 和 `segment_lengths/` 下的分位数等摘要；有填充率时打印 `padding_fraction` | `datasets.segment_lengths` 含完整直方图；另存 `segments_per_row`、`padding_fraction` 和 `counts.segments` | 本例段长均值 `231.5`；缺 padding mask 时 `padding_fraction=null`，`unavailable` 中包含 `padding_mask` |
| Packing 边界 / `datasets.packing_boundary_check` | 监控行：`data/local/packing_checks=2`；发现错误时增加 `data/local/packing_failure_types`；不可检查的项列入 `data/local/unavailable` | `datasets.counts.packing_checks`、`packing_failures`、`unavailable` | 实跑共 80 次检查，失败列表为空；受控错误检出结果见下方数据验证表 |

### 3.2 每步训练与监控指标

`<层名>` 的实际例子为 `model.layers.9.mlp.experts`。除另行注明外，样例仍为 rank0 step5。

| 功能 / 开关 | 日志里打印什么 | JSONL 里保存什么 | 验证结果 |
| --- | --- | --- | --- |
| 基础训练指标 / 原有日志 | 基础行：`training/total_loss`、`foundation_loss`、`grad_norm`、`lr`，均带 `training/` 前缀；另有 `step/epoch` | `train_step.metrics` 保存同名数值，`step/epoch` 为事件字段 | 开关组与关闭组的 loss、全局 norm、lr 逐步一致 |
| 基础计数、吞吐和显存 / 原有 meter | 基础行：`data/step_samples`、`consumed_samples`、`step_tokens`、`consumed_tokens`；`performance/step_time`、`tokens_per_second`；`memory/device_max_allocated_gb`、`device_max_reserved_gb` | `train_step.metrics` 保存同名字段；monitor 开启时另有 `data/step_input_tokens`、`performance/input_tokens_per_second` | 样例有效 token 为 `3143`，累计 `12794`；输入 token 为 `4114`；每步样本 `8`，累计 `40`；显存结果见第 4 节 |
| 剩余时间 / 进度格式 | 基础行前缀：`3/20 [ETA 02:50]` | ETA 为进度展示，不另存 JSONL 指标；JSONL 保留 `step/epoch` | CPU 回调验证了新启动、续训、无有效速度和结束时的 ETA |
| Step 分块耗时 / `timing` | 基础行：`timing/host/` 下的 `data_wait`、`batch_h2d_transport`、`get_batch`、`h2d_submit`、`forward`、`backward`、`gradient_prepare_clip`、`optimizer`、`scheduler` | `train_step.metrics` 中保存同名耗时；例如 `timing/host/forward=2.1852043399121612` | 每步各阶段有记录；单位为秒，嵌套阶段分别计时 |
| Local loss / `local_loss` | 监控行：`training/local_foundation_loss=8.99672`；micro loss 不逐条打印 | `local_micro_loss`：`name/micro_step/values=[loss,tokens]`；`local_step_loss`：`name/loss/tokens/metrics` | 每 rank 10 条 micro + 5 条 step；两个 micro 加权得到 step loss，再跨 rank 加权与全局 loss 对齐 |
| Local grad norm / `local_grad_norm` | 监控行：`training/grad_norm_local_post_reduce_pre_clip=15.7152` | `local_grad_norm`：`scope=rank`、`device`、`parameter_count=348`、`norm_type=2`、`stage=post_reduce_pre_clip`、`values` 和 `metrics` | 每 rank 5 条，值有限，rank/step 和采集阶段正确 |
| EP 汇总 / `moe.enabled` | 监控行：`moe/<层名>/max`、`mean`、`max_vio`、`empty_expert_fraction`、`accepted_assignments`、`attempted_assignments`、`dropped_assignments`；另有跨已观测层最大值 `moe/max_vio` | 每层 `expert_load` 保存 `module/scope/summary/metrics`；`expert_load_summary.metrics` 保存 `moe/max_vio` | 本层 max=`1090`、mean=`128.5625`、max_vio=`7.4783665532`；20 层 × 5 步，每 rank 100 条汇总 |
| EP 完整分布 / `moe.record_distribution` | 沿用 EP 汇总字段，不打印 256 项向量 | `expert_load.counts` 增加聚合向量；新增 `expert_load_local`，用 `values` 保存本 rank 向量，并带 `module/scope/attempted_assignments` | 每 rank 新增 100 条局部分布；各 rank 局部计数之和等于聚合计数，summary 可由向量复算 |
| EP 层筛选与频次 / `moe.layers`、`moe.sampler_steps` | 监控行只含被选择且本步采样的层 | 上述 EP 事件只记录对应层和 step | `[0,5,10]` 每 rank 15 条聚合事件；间隔 2 时仅 step2/4，各 20 层，共 40 条 |
| Muon NS / `optimizer.ns_norm` | Muon 时，监控行按调用打印 `optimizer/ns_norm_mean/call_N`、`optimizer/ns_norm_max/call_N`、`optimizer/ns_norm_min/call_N`；AdamW 用例 step1 打印 `unavailable/ns_norm="no instrumented Muon NS call on this rank"` | Muon 时，`ns_norm` 保存 `call/stage=post_ns_pre_scale/values/matrix_owners/metrics`；AdamW 保存 `unavailable` 事件和原因 | 2026-11-29 小混合 Qwen 八卡 20 步，rank0 140 条 NS 记录，值有限、参数归属明确；本轮 AdamW 提示与其不执行 NS 的行为一致 |
| 实际每卡 TFLOP/s / `training.log_tflops` | 基础行：`performance/tflops_per_device`，样例值约 `1.17667232` | `train_step.metrics` 保存速率；`flops_coverage` 保存 `complete/blocks`，缺块时保存 `complete=false/missing_blocks` | 每 rank 5 条 coverage，291 块，含 15 层 GDN；块总量 / step_time / 8 / 10¹² 与输出一致 |

### 3.3 保存、输出与结束

| 功能 | 日志里打印什么 | JSONL 里保存什么 | 验证结果 |
| --- | --- | --- | --- |
| HF 权重保存 | 组件原有权重保存日志；独立 timer 打印 `phase=weights_save` 耗时 | 当前不单独保存 timing 事件 | 2026-11-29 小模型八卡完成导出并记录耗时 |
| 同步 / 异步 checkpoint | 组件日志如 `Sync DCP save completed:`、`Async DCP save dispatched:`；独立 timer 打印各阶段 `timing:` 日志，异步完成保留提交 step 与 outcome | 当前不单独保存 timing 事件 | 八卡同步/异步用例均通过；从 step10 恢复再跑 10 步，loss/norm/lr、权重和 optimizer/scheduler 一致 |
| JSONL 输出 / `sinks` 包含 `jsonl` | 不额外逐事件打印；基础行与监控行由 `console` 控制 | `<output_dir>/<run_id>/rank_N.jsonl`，每行一个事件 | 8 份文件，run_id 一致；本轮各项事件按 rank/step 对账通过 |
| TensorBoard / `sinks` 包含 `tensorboard` | 不增加 step 终端行 | JSONL 留底；另写 TensorBoard event 文件中的标量 | 5 个 loss 点的 step/value 与 rank0 JSONL 一致 |
| W&B / `sinks` 包含 `wandb` | monitor 不增加 step 终端行，SDK 可输出自己的初始化/关闭日志 | JSONL 留底；另存原生 run 的标量、token Table 和 expert Table，字段映射见第 2.2 节 | offline 文件对账通过；在线回放的 835 个标量点逐值一致、205 份表格文件齐全，截图及内容抽查见第 2.3 节 |
| 不可用项 | 采样步的监控行使用 `unavailable/<指标>` 和 `data/local/unavailable` 说明原因；独立 `unavailable` 事件按指标/原因去重；数据不可用项随每次数据采样记录 | 独立 `unavailable` 事件保存 `metric/reason`；数据事件用自身 `unavailable` 列表 | AdamW 的 NS、缺 padding mask 等原因与实际输入一致 |
| 关闭与丢弃计数 | 关闭时排空尚未输出的 step 汇总，不另打印独立关闭指标行；发生丢弃时相关 step 输出 `monitor/dropped_summaries` | `monitor_closed` 保存 `dropped_summaries/dropped_remote_records` | 本轮各 rank 两项均为 0，输出正常关闭 |

### 3.4 数据分布和 packing 检查

图取自本轮 `all_sinks` 的真实 JSONL，核对 8 rank × 5 steps = **40 条 datasets**。
rank0 step5 输入 926、有效监督 728；Top-1 为 token 198，
count=49，占输入的 5.292%。

![输入/监督长度分布和 Top-N token](assets/trainer_monitor_token_distribution.png)

长度图汇总 rank0 的 10 个 CP 前源行；绘图合并区间，数值核对使用原始精确直方图。
输入和有效监督长度之差包含 shift/mask 等口径，不能直接当作 padding。

![逐步 token 数与各 rank packing 检查](assets/trainer_monitor_packing_checks.png)

每 rank 10 次检查，共 80 次、0 失败；来源边界和段尾 target 元数据均存在。
CP 副本可能检查同一份源数据，80 表示实际检查次数，不表示 80 份不同样本。
这验证打包后源边界/target 的保持关系；不证明原始样本标签本身正确，也不覆盖 position/attention kernel 隔离。
本配方没有 padding mask，因此没有输出实际填充率；null 与 unavailable 成对出现，不能当作 0%。

另外用受控 UT 确认检查器能发现错误，设备训练未注入这些错误：

| 受控输入 | 实际断言 |
| --- | --- |
| 两个预移位样本 `[11,12,13]→[12,13,14]`、`[21,22,23]→[22,23,24]`，保持合法段尾 14/24 | 单/双样本、对齐和固定 padding 均无失败 |
| 第一段末尾 label 从 14 改为下一段的 21 | 检出 boundary_target_mismatch |
| padding label 改成 99 | 检出 padding_target |
| 第一段结束 offset 从 3 改成 2 | 检出 packing_document_boundaries |
| 缺少 packing_metadata | packing_target_provenance unavailable，不猜测跨段泄漏 |
| 两个 micro `[1,1,1,9,9]`、`[2,2,2,9,9]` | step Top-1 为 token9/count4，先合并计数再取榜单 |

这些是 monitor 判断规则和统计逻辑的验证。此前 146 次误报来自 monitor 把合法段尾 target 判错；
修正的是该监控规则，训练 packing 和标签处理逻辑保持不变。

## 4. 每个开关耗时多少

每组重新启动同一八卡配方跑 5 steps，在验收入口用 perf_counter 包住原 `TextTrainer.train_step` 调用，
包含 get_batch、训练、指标处理和本步日志调用；只记录主线程墙钟，不插入设备同步或通信。每步取 8 rank 的最大值，
**剔除 step1，取 step2–5 四个样本的算术平均**；原始逐 rank 5 个耗时全部保留。
另测 `_train_epoch` 的完整 5-step 循环墙钟（包含 step1 和 iterator 初始化），以及 `MonitorSession.close` 的退出排空时间。
先预热，再关闭/基础组；单开各项，在中途和末尾重跑基线。基础组开启 console/jsonl，关闭额外采集，datasets 的采样间隔为 100。
数据子项对照 datasets_counts；EP 分布/层筛选/频次对照 ep_summary；远端 sinks 对照相同采集项，避免把 recorder 和 sink 成本混算。

`step_time` 是既有 meter 的计时边界，结束后的指标处理和日志写入不在其中。
另从原日志毫秒时间戳计算进度行 1→2、2→3、3→4、4→5 的平均间隔，包含前一条进度行之后的 monitor/日志工作；
这是日志周期观察值，非逐行严格对应同一步全部工作的计时，也不含最后一步的关闭排空。仅 JSONL 没有进度行，不计算此观察值。
`变化=(本组平均/对照平均−1)×100%`。正值为耗时增加，负值为本次观察到耗时下降；不是吞吐下降百分比。
5-step 进程总时长包括启动、加载、训练和退出，不含组间等待；会受文件缓存/驱动初始化影响，不能单独归因于开关。
显存列为 **rank0 累计 allocated 峰值**相对对照的差值，单位 KiB；不是全部设备/主机/pinned 内存测量。

| 用例与配置差异 | 完整 step 平均 s | 对照组 | 耗时变化 | 五步循环 s | monitor 关闭 s | 进程总时长 s | allocated 差 KiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `disabled_warmup`：设备预热：monitor 关闭 | 3.428140 | — | — | 34.861 | 0.000 | 76.72 | +0 |
| `disabled`：关闭基线 | 3.475081 | — | — | 35.031 | 0.000 | 85.02 | +0 |
| `base`：基础 monitor（console/jsonl） | 3.441593 | disabled | -0.96% | 33.917 | 0.000 | 75.92 | +0 |
| `timing`：timing | 3.431682 | base | -0.29% | 34.413 | 0.000 | 76.27 | +0 |
| `datasets_counts`：数据计数，采样间隔 1 | 3.451013 | base | +0.27% | 34.235 | 0.000 | 75.33 | +0 |
| `datasets_lengths`：数据长度分布 | 3.436487 | datasets_counts | -0.42% | 34.248 | 0.000 | 75.41 | +0 |
| `datasets_top20`：数据 Top-20 | 3.461060 | datasets_counts | +0.29% | 35.183 | 0.000 | 77.73 | +0 |
| `packing_stats`：packing 统计 | 3.424315 | datasets_counts | -0.77% | 34.071 | 0.000 | 76.32 | +0 |
| `packing_check`：packing 边界检查 | 3.415439 | datasets_counts | -1.03% | 33.347 | 0.000 | 75.62 | +0 |
| `template`：首个模板 | 3.374920 | base | -1.94% | 33.988 | 0.000 | 74.67 | +0 |
| `data_debug`：datasets.log_level=debug | 3.430156 | base | -0.33% | 33.331 | 0.000 | 75.46 | +0 |
| `base_mid`：中途基础组复跑 | 3.449868 | base | +0.24% | 34.187 | 0.000 | 76.33 | +0 |
| `local_loss`：local loss | 3.499618 | base | +1.69% | 34.800 | 0.000 | 76.72 | +0 |
| `local_grad_norm`：local grad norm | 3.474819 | base | +0.97% | 36.026 | 0.000 | 90.27 | +0 |
| `ns_adamw`：NS 开关（AdamW 不适用） | 3.424593 | base | -0.49% | 34.760 | 0.000 | 76.27 | +0 |
| `ep_summary`：EP 全层汇总 | 3.378026 | base | -1.85% | 34.272 | 0.000 | 75.88 | +28 |
| `ep_distribution`：EP 增加完整分布 | 3.499616 | ep_summary | +3.60% | 35.646 | 0.000 | 77.32 | +0 |
| `ep_layers`：EP 仅 0/5/10 层 | 3.477227 | ep_summary | +2.94% | 34.357 | 0.000 | 76.52 | -24 |
| `ep_sample2`：EP 每 2 步采样 | 3.382677 | ep_summary | +0.14% | 34.634 | 0.000 | 82.47 | -28 |
| `tflops`：实际每卡 TFLOP/s | 3.455330 | base | +0.40% | 34.621 | 0.000 | 76.21 | +0 |
| `console_only`：仅 console | 3.380476 | base | -1.78% | 33.207 | 0.000 | 74.11 | +0 |
| `jsonl_only`：仅 JSONL | 3.394304 | base | -1.37% | 34.480 | 0.000 | 76.12 | +0 |
| `all_collect`：全部采集 + console/jsonl | 3.436284 | base | -0.15% | 33.763 | 0.000 | 75.32 | +32 |
| `tensorboard`：全部采集 + TensorBoard | 3.509561 | all_collect | +2.13% | 34.902 | 0.008 | 76.62 | +0 |
| `scalar_collect`：全部标量（无 expert/token 表） | 3.393481 | base | -1.40% | 33.226 | 0.000 | 74.26 | +32 |
| `wandb_scalars`：标量 + W&B offline | 3.522867 | scalar_collect | +3.81% | 34.706 | 0.108 | 75.66 | +0 |
| `wandb_tables`：全部采集 + W&B offline | 4.931951 | all_collect | +43.53% | 40.345 | 1.378 | 82.38 | +0 |
| `all_sinks`：全部采集 + 终端 / JSONL / TensorBoard / W&B 输出 | 4.934115 | all_collect | +43.59% | 41.330 | 1.369 | 84.53 | +0 |
| `base_end`：末尾基础组复跑 | 3.384969 | base | -1.65% | 34.242 | 0.000 | 76.01 | +0 |
| `disabled_end`：末尾关闭组复跑 | 3.357381 | disabled | -3.39% | 33.213 | 0.000 | 74.46 | +0 |

基础组中途/末尾相对首组分别为 +0.24% / -1.65%；
末尾关闭组相对首次关闭为 -3.39%。据此解读小幅差异，不宣称“负开销”或“零开销”。
全开四个 sinks 相比关闭组增加 41.99%；全部采集 + console/jsonl 相比基础组变化为 -0.15%。
全开进度行间隔相比关闭增加 41.84%，用于补充 step_time 未覆盖的日志阶段。
W&B 标量相对同采集配置增加 3.81%，完整分布表输出增加 43.53%，退出排空约 1.38 s；
这组对照将主要耗时增加定位到 W&B 完整分布表输出，具体 SDK/序列化热点仍需进一步分析。
**全开性能仍需优化**；表中 monitor 关闭时间四舍五入为 0.000 s 的项表示小于 0.5 ms，不表示无成本。

历史 2026-11-29 的八卡 20-step 对照：关闭/全开 loss、全局 norm、lr 逐值一致；
step6–20 中位耗时 3.757560 / 5.116950 s（+36.18%），rank0 allocated 增量 32 KiB，reserved 相同。
历史与本轮的源码、训练总步数和统计窗口不同，分别报告，不拼接计算开关成本。

## 5. 单测与专项验证结果

| 验证项目 | 日期与场景 | 检查内容 | 结果 |
| --- | --- | --- | --- |
| 计时与采集接口回归 | 2026-12-04；隔离 CPU 环境，Trainer 八份单测及梯度裁剪、Muon、取数、MoE 六份单测 | 独立计时、显式接收者隔离；两种 checkpoint 重计算去重、重复模块调用与 micro 累加；裁剪前梯度范数、Muon、数据及输出回归 | **216 项测试、148 项子测试通过** |
| 监控单测 | 2026-12-03；Monitor session、Logging callback、FLOPs | 计数/加权、采样、rank/step、packing、输出、阶段作用域、ETA、标准块公式 | **48 项测试、42 项子测试通过**；三份测试的 pylint 与样式检查通过 |
| W&B 在线回放 | 2026-12-04；本地 conda `wandb`，SDK 0.31.3，回放 12-03 八卡 5-step rank0 记录 | 官方 SDK 上传、服务端 history 逐值回读、Table 引用与文件、页面截图 | **225 条 history、835 个标量点一致；205 份表格齐全，3 份内容抽查一致**；详见第 2.3 节 |
| Muon NS | 2026-11-29；小混合 Qwen、八卡、20 步 | NS 数值、记录数量、参数归属 | rank0 共 140 条 NS 记录，值有限、参数归属明确 |
| 同步与异步保存恢复 | 2026-11-29；小模型、八卡；step10 恢复后继续 10 步 | loss/norm/lr、权重、optimizer/scheduler、run_id、保存/等待/恢复 timing | 数值和训练状态对齐，run_id 恢复正确，各阶段耗时记录齐全 |
| HF 权重保存 | 2026-11-29；小模型、八卡 | 导出文件及 `weights_save` 事件 | 权重文件生成，耗时记录齐全 |

本次静态检查中，MonitorSession 的 4 条类型推断诊断在原版本上同样存在；其余受检修改文件通过。

## 版本、复现与证据

本轮源码为 `3af94731` 加移除 MFU 的工作区补丁；测试前后核对 Python/YAML 文件，完整配置、计时入口及逐 rank 加载路径随证据保存。
当时的验收快照已合入 `d8f47e42`；取回结果时核对的 2,702 个 Python/YAML 文件均与实跑清单一致。
该一致性结论限定于当时核对的版本，不包含后续接口、日志及测试调整。
两个完整核对脚本各通过 30 组，W&B 原生文件回读通过 3 组；本地已验证证据包及 1,087 个内容文件的 SHA-256。
证据包 SHA-256：`f9e2b478353e3cf2e7c14fb4ac8fbcb23615ecfba421cf7afdef15aa6d83bd3b`。
2026-12-04 分段计时重构的 CPU 回归日志：`/home/chaoran/youchu_valid/hp-monitor-timers-20261204-pRnDVr/test.log`。
此前保留单测的复跑日志位于服务器 `/home/chaoran/youchu_valid/hp-monitor-eta-20261203-KtRUYf/remaining-ut.log`，
与下面的八卡矩阵归档分别保存；归档中的 `ut.log`、`config-format-ut.log` 是当时的回归结果。
服务器根目录：`/home/chaoran/youchu_valid/hp-monitor-switches-20261203/`，以下路径相对此根目录。

```text
tflops/
├── run-matrix.py、precise-entry.py、matrix-plan.json
├── matrix-results.json、verification.json、details-verification.json、wandb-readback-verification.json
├── final-source-manifest.json、source-verification.json、tflops-code.patch
├── disabled/、base/、…、all_sinks/、disabled_end/
│   ├── config.yaml、command.txt、preflight.txt
│   ├── train.log、exit_code.txt、result.json、measurement-rank-N.json
│   └── metrics/<run_id>/rank_N.jsonl、wandb/…
├── ut.log、config-format-ut.log
└── evidence.tar.gz、evidence-files.json
```

本机原始证据在 `/tmp/hp-monitor-switches-20261203/evidence/`。临时目录不保证长期保留，复验前核对源码身份、设备空闲、editable import 和本地模型/数据路径。
前一批试跑发现克隆 venv 的 easy-install.pth 残留旧 editable 路径；已清除并重新安装当前源码。
从源码目录外核对导入，并在每 rank 启动和退出时断言所有已加载项目模块位于本次快照。
旧批保存在 `old-import-not-current-validation/`，不纳入本报告结果；最终源码哈希和实际加载路径都随证据归档。
local_grad_norm 一次测量与其他用户任务时间重叠，功能对账通过，耗时排除并重测；原记录在 `excluded-contention/`。
等待脚本只在八卡空闲时启动，资源占用时保留进度等待；本报告采用最终完整且未被排除的用例。

历史证据目录：`hp-monitor-packing-fix-20261129`（20-step 对照），`hp-monitor-no-fsdp-check-20261129`（小模型 Muon/保存恢复）。
历史结果按其版本适用；本轮 30 组输出与耗时以该批归档证据为准。
