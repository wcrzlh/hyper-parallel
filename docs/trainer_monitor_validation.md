# Trainer monitor 自验报告

八卡实测源码：`b550fca6`；日期：2026-12-07。完成 **35 组**，训练退出与字段检查通过 **35 组**。

本次短测：全采集仅 console 的相邻日志间隔均值为 **4.300 s**，相同采集开启 TensorBoard＋W&B（含逐层 Table）为 **6.132 s，变化 42.59%**。功能输出核对通过，完整表格输出的耗时明显增加。各项独立结果见第 4 节。

当前代码口径对应 `monitor_dev@8c761647`，计时与日志格式调整及其核对结果见第 2 节；本报告在 `monitor_dev_bak` 归档。

## 1. 验证环境与配方

| 环境 | 本次使用 |
| --- | --- |
| 服务器 | `chaoran@8.92.7.129` |
| 设备 | 8 × Ascend 910B3；每组启动前等待八卡空闲 |
| 运行环境 | trainer_tp 派生独立 venv、CANN 9.1.0 |
| 环境版本 | Torch 2.9.0、torch_npu 2.9.0.post6、Transformers 5.13.0；见 `environment.txt` |

| 模型/训练 | 本次使用 |
| --- | --- |
| 模型 | Qwen3.6-35B-A3B 的既有 20 层权重视图：15 GDN + 5 full-attention、256 experts、top-k 8 |
| Trainer/数据 | TextTrainer、当前 train_online.yaml 配方、decif-30k、长度上限 4096 |
| 并行/精度 | EP2 / CP2 / FSDP8、expert EDP4、TP1 / PP1；BF16 参数、FP32 梯度规约、full AC |
| batch | global 8、micro 1；每 rank 每 step 两个 micro-batch |
| 主矩阵 | AdamW、seed 42、确定性设置；30 组 × 5 steps，含预热和重复对照 |
| 补验 | Muon 关闭/开启 NS 各 5 steps；同步 DCP、异步 DCP、HF 各 2 steps 保存 |
| W&B | 官方 SDK offline；读回历史记录和 Table 文件 |

## 2. 当前输出格式与实测核对

下表字段按当前代码列出；35 组训练的数值、开销和 SDK 对账仍对应 `b550fca6` 原始记录。格式调整的检查结果单列在下方。

| 功能 | rank 日志 | SDK 输出及本轮核对 |
| --- | --- | --- |
| monitor 关闭 | 仅 report rank 的进度日志，含 ETA、loss、全局 grad norm、lr、吞吐/数据量/显存 | 无 monitor 诊断、无 timing |
| monitor 基础开关 | 每 rank 每 step 一行 `training metrics: step=… rank=…`；拉起阶段单独 `timing:` | timing 只打日志，不写 SDK；没有 monitor JSONL |
| datasets 计数/长度 | `data/input_tokens`、有效监督 token、rows；输入/监督长度 histogram、min/max/mean/p50/p90/p99 | 长度 histogram 与 mean 复算；标量依后端写入 |
| Top-20 | `data/top_tokens` 的 token_id、count、fraction | W&B Table；核对降序、数量和 fraction=count/input_tokens |
| packing | segment_lengths、segments_per_row、packing_checks、packing_failures | 仅使用已有 batch 字段；具体结果见下一节 |
| 模板/日志级别 | 首条 rendered template；数据日志级别配置 | 核对模板确实出现，训练数值不变 |
| local_loss | 每个 micro 的 loss/tokens、rank 局部加权 loss | 用两个 micro 的 token 权重复算 step local loss |
| local_grad_norm | 一个 `training/local_grad_norm` 对象，按参数名保存 `mean`、`max`、`micro_batches` | 原始 micro 梯度 norm 的 step 内 mean/max；核对有限值、mean≤max、micro 数为 2 |
| EP | 每层 mean/max/max_vio/empty fraction/分配数；可选 global/local expert 向量 | 核对 20 层、指定 [0,5,10]、每 2 step 采样；256 项 global 向量之和=accepted，max_vio=max/mean−1 |
| FLOPs | 块覆盖状态、FLOPs；进度日志实际每卡 TFLOP/s | 核对 coverage complete；这里是训练算量估算对应的吞吐，不是 MFU |
| Muon NS | 参数对应的 `optimizer/ns_norm_values` | 实际 Muon 用例核对非空、有限；AdamW 用例单独核对 unavailable |
| checkpoint | 每 rank 仅一个总 `checkpoint_save` timing | 实际保存文件清单；同步 DCP/HF 为主机保存调用耗时，异步 DCP 为提交返回耗时 |
| TensorBoard/W&B | 本 rank local 指标仍在各自日志 | 默认 rank 7 写；另测 report_rank=0。读回 5 个 loss step 与日志对齐；timing 不进 SDK |

`b550fca6` 实跑日志中的启动 timing：`distributed_init`、`process_groups`、`pretrained_weights_load`、`model_build`、`tokenizer_processor_load`、`data_transform_build`、`dataset_build`、`dataloader_build`。

### 当前代码的日志格式更新（2026-12-07）

| 项目 | 当前格式与检查结果 |
| --- | --- |
| 数据字段 | 使用 `data/XXX`，数据范围由日志行的 `rank` 标明 |
| 局部梯度 | 只打印一次 `training/local_grad_norm`，参数名放在对象内；`mean/max` 仍为 step 内各 micro 梯度 norm 的均值/最大值 |
| 缺失数据 | 删除 `data/unavailable` 及其原因收集逻辑；缺少输入时跳过对应统计，已有 packing 边界的实际检查失败仍输出 |
| SDK | W&B/TensorBoard 保留逐参数 `micro_mean/micro_max` 标量 key，便于分别绘图 |
| 本次检查 | 本地实际日志格式化函数通过两 rank、两参数检查：每步一行、参数不覆盖、计数与失败列表不重名；语法、字段删除和文档检查通过 |
| 服务器复验 | 本次 SSH banner 握手超时，未新增服务器回归或八卡训练结果；原 35 组实测值保持不变 |

日志格式示例：

```text
training metrics: step=3 rank=0 data/valid_tokens=3275 training/local_grad_norm={"a.weight": {"mean": 2.44949, "max": 3.5, "micro_batches": 2}, "b.weight": {"mean": 1.0, "max": 2.0, "micro_batches": 2}}
```

### 当前代码的计时口径更新（2026-12-07）

| 项目 | 当前实现 / 核对结果 |
| --- | --- |
| 数据准备日志 | 原四项细分计时统一为 `data_build`；一次数据准备每 rank 输出一条总耗时 |
| 区间 | 从 tokenizer/processor 加载开始，到数据管线初始化和训练迭代数计算完成，包含 transform、dataset、collator、dataloader；不含训练中的逐 batch 处理 |
| 覆盖入口 | BaseTrainer、TextTrainer、VLMTrainer；均仅保留一对 `data_build.start/stop` |
| 本次核对 | Python 语法、计时区间及剔除 timer 调用后的 AST 对比通过；训练调用及顺序保持一致，文档检查通过 |
| 实测数据 | 本报告 35 组耗时仍对应 `b550fca6` 的原始日志；新的 `data_build` 总时长待实跑采集，不使用旧四项之和替代 |

当前日志格式（秒数由实跑产生）：

```text
timing: rank=7 step=0 phase=data_build duration_seconds=<实测秒数> outcome=ok
```


### CI 2961 修复与本地检查（2026-12-07）

[CI 2961](https://log-build.mindspore.cn/job/Hyper-parallel_Github_Gate/2961) 测试的是 `cc3b42a9`。以下三项修复已合入 `monitor_dev@8c761647`。

| 失败项 | 修复内容 | 本次检查 |
| --- | --- | --- |
| NPU Smoke 配置解析 | 六份配方清理旧 `debug.check_nan_inf/check_dataset`；启用的数据检查与模板配置迁移至 `monitor.datasets` | 六份 YAML 解析通过，训练参数逐项对比未变 |
| distributed 依赖分层 | EP 直接调用已注入的 `statistics_callback`，移除对 trainer 的导入；保留编译保护与原上报内容 | 执行原 `test_zero_dependency_lint` 静态检查通过 |
| CPU 重计算单测 | CPU fixture 将 checkpoint 默认设备设为 CPU，并在清理时恢复；保留两种重计算模式与原断言 | Python 语法及 Pylint 通过；尚未复跑该单测 |

修改的两个 Python 文件通过本地 Pylint、语法和复杂度检查，`git diff --check` 通过。按用户要求，本次不做服务器 UT/NPU Smoke 复验；以上为修复及静态检查结果，原 35 组训练实测数据保持不变。

## 3. Packing 结果

- `packing_stats`：8 ranks × 5 steps，记录 80 次 micro-batch 边界统计/检查；报告失败数 0。
- `packing_check`：8 ranks × 5 steps，记录 80 次 micro-batch 边界统计/检查；报告失败数 0。

`b550fca6` 实跑中 packing 保持开启，未修改 collator、数据处理或训练 packing。边界检查覆盖已有 `cu_seq_lens` 的顺序、覆盖范围、跨行边界。配方未提供可用 padding mask/CPU positions 的项目标记 unavailable，`padding_fraction=null`；不将其算作通过填充率、位置重置或 attention kernel 隔离验证。

当前 `8c761647` 已移除 position reset、padding target 检查和 `data/unavailable` 输出；只检查已有 `cu_seq_lens` 的类型、顺序、覆盖与行边界。没有现成 padding mask 时省略 `padding_fraction`。以上 80 次检查统计保留实跑版本口径。

## 4. 逐项运行及开销

均值取 step 2–5（每组四个样本）。`meter` 为训练现有 step_time，相邻日志间隔还包含两条进度日志之间的监控/写出工作。进程总墙钟另存结果 JSON，含模型加载及退出。

最初 `base` 的 meter 均值异常为 14.65 s，保留原始结果并排除开销比较；改用重复对照 `base_mid`。独立 recorder 与其最小依赖对照，后端与相同采集配置对照。负百分比表示本轮波动，不解释为监控加速或零成本。

| 用例 | 结果 | steps | meter 均值(s) | 日志间隔(s) | 开销对照 | 日志间隔变化 |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| disabled_warmup | 通过 | 5 | 4.1410 | 4.1522 | — | — |
| disabled | 通过 | 5 | 4.0959 | 4.1068 | — | — |
| base | 通过；排除性能比较 | 5 | 14.6510 | 14.6632 | disabled | — |
| datasets_counts | 通过 | 5 | 4.0965 | 4.1072 | base_mid | -0.08% |
| datasets_lengths | 通过 | 5 | 4.0781 | 4.0888 | datasets_counts | -0.45% |
| datasets_top20 | 通过 | 5 | 4.0671 | 4.0810 | datasets_counts | -0.64% |
| packing_stats | 通过 | 5 | 4.1305 | 4.1420 | datasets_counts | +0.85% |
| packing_check | 通过 | 5 | 4.1168 | 4.1290 | datasets_counts | +0.53% |
| template | 通过 | 5 | 4.0948 | 4.1058 | base_mid | -0.12% |
| data_debug | 通过 | 5 | 4.0869 | 4.0985 | base_mid | -0.29% |
| base_mid | 通过 | 5 | 4.0973 | 4.1105 | disabled | +0.09% |
| local_loss | 通过 | 5 | 4.0721 | 4.0838 | base_mid | -0.65% |
| local_grad_norm | 通过 | 5 | 4.2369 | 4.3002 | base_mid | +4.62% |
| local_grad_regex | 通过 | 5 | 4.1160 | 4.1285 | base_mid | +0.44% |
| local_grad_regex_list | 通过 | 5 | 4.1430 | 4.1580 | base_mid | +1.16% |
| ns_adamw | 通过 | 5 | 4.0736 | 4.0850 | base_mid | -0.62% |
| ep_summary | 通过 | 5 | 4.1050 | 4.1190 | base_mid | +0.21% |
| ep_distribution | 通过 | 5 | 4.0934 | 4.1098 | ep_summary | -0.22% |
| ep_layers | 通过 | 5 | 4.0833 | 4.0955 | ep_summary | -0.57% |
| ep_sample2 | 通过 | 5 | 4.1295 | 4.1457 | ep_summary | +0.65% |
| tflops | 通过 | 5 | 4.0485 | 4.0592 | base_mid | -1.25% |
| all_collect | 通过 | 5 | 4.2279 | 4.3002 | base_mid | +4.62% |
| tensorboard | 通过 | 5 | 4.3466 | 4.4235 | all_collect | +2.87% |
| scalar_collect | 通过 | 5 | 4.2713 | 4.3375 | base_mid | +5.52% |
| wandb_scalars | 通过 | 5 | 4.3591 | 4.4195 | scalar_collect | +1.89% |
| wandb_tables | 通过 | 5 | 5.9107 | 5.9062 | all_collect | +37.35% |
| all_outputs | 通过 | 5 | 6.1426 | 6.1317 | all_collect | +42.59% |
| report_rank0 | 通过 | 5 | 6.0088 | 6.0135 | all_outputs | -1.93% |
| base_end | 通过 | 5 | 4.0968 | 4.1075 | disabled | +0.02% |
| disabled_end | 通过 | 5 | 4.1379 | 4.1495 | disabled | +1.04% |
| muon_base | 通过 | 5 | 4.3715 | 4.3825 | — | — |
| muon_ns | 通过 | 5 | 4.3194 | 4.3325 | muon_base | -1.14% |
| save_dcp | 通过 | 2 | 4.6559 | 4.6700 | — | — |
| save_dcp_async | 通过 | 2 | 4.7298 | 4.7420 | — | — |
| save_hf | 通过 | 2 | 4.6516 | 4.6630 | — | — |

### 显存与数值

| 用例 | report rank 最大 allocated (GiB) | 最大 reserved (GiB) |
| --- | ---: | ---: |
| disabled | 43.4103 | 45.3066 |
| base_mid | 43.4103 | 45.3066 |
| local_grad_norm | 43.4104 | 45.3066 |
| all_collect | 43.4105 | 45.3066 |
| all_outputs | 43.4105 | 45.3066 |
| muon_base | 18.7258 | 20.7676 |
| muon_ns | 18.7258 | 20.7695 |

AdamW 主矩阵：30/30 组的 loss、全局 grad norm、lr 与 disabled 在日志打印精度下逐 step 一致。Muon NS 与 Muon 自己的关闭对照比较：`True`。保存组是 2-step 调度，单独检查训练/文件/timing，不与 5-step 学习率序列比较。

## 5. SDK 与保存实物

| 用例 | TensorBoard 文件数 | W&B run / loss steps / Table 文件数 | 保存文件数 / 大小 | rank 7 总保存计时(s) |
| --- | ---: | --- | --- | ---: |
| tensorboard | 1 | — | — | — |
| wandb_scalars | 0 | 1 / 5 / 0 | — | — |
| wandb_tables | 0 | 1 / 5 / 205 | — | — |
| all_outputs | 1 | 1 / 5 / 205 | — | — |
| report_rank0 | 1 | 1 / 5 / 205 | — | — |
| save_dcp | 0 | — | 10 / 33.23 GiB | 10.6369 |
| save_dcp_async | 0 | — | 18 / 33.23 GiB | 5.7336 |
| save_hf | 0 | — | 14 / 33.25 GiB | 56.2846 |

W&B 的三个表格用例分别包含 205 个 Table 文件：5 个 Top-20、100 个 global expert 分布、100 个 local expert 分布；逐项与对应 report rank 的控制台数据核对。W&B 为本轮离线文件回读验证。模型保存组保存权重；成功后按脚本清理本次产生的大权重文件，保留路径/大小清单、完整 rank 日志和 SDK 文件。未测试 optimizer-state 恢复或在线 W&B 上传。

## 6. 异常与证据入口

35 组检查范围内未发现训练失败或输出核对失败。

- 服务器运行目录：`/home/chaoran/youchu_valid/hp-monitor-full-b550fca6-20261207`。
- `matrix-plan.json`：配置矩阵；`matrix-results.json`：每组结果；`comparisons.json`：数值/耗时对照。
- 每组 `config.yaml`、`command.txt`、`execution.json`、`rank_logs/`、`diagnostics-decoded.json`、`result.json`。
- `device-audit.jsonl` 是验证脚本的设备占用证据，不是 monitor 的 JSONL 输出。
- 脚本包中 `run.sh` 为入口，支持断点续跑、指定用例和仅重新分析；见 `README.md`。

## 7. 历史 W&B 在线验证与页面说明（2026-12-04）

**完整结果：[Qwen3.6 MoE 八卡 5-step 在线 run](https://forge.coreweave.com/wandb/jhwt/hyper-parallel/runs/if21ggv2)。**
本次将 2026-12-03 `all_sinks` 的 rank0 记录通过官方 SDK 回放到线上；原训练为八卡 Ascend 910B3、Qwen3.6 MoE 20 层配方，上传环境为本地 `wandb` conda、SDK 0.31.3。
这是 12 月 3 日训练记录的在线回放，与前文 12 月 7 日的 35 组复验是两批证据。截图保留当时的字段、rank0 写入及 timing 后端输出。当前代码使用 `report_to`，默认最后一个 rank 写 SDK，timing 只打印日志。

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

### 页面分组总览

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

### Training：loss、梯度与学习率

![W&B 训练指标](assets/trainer_monitor_wandb_training.jpeg)

| 图中字段 | 含义与范围 | step5 |
| --- | --- | --- |
| `training/total_loss` | Trainer 规约后用于日志的全局总 loss | 9.324590683 |
| `training/foundation_loss` | 全局基础语言模型 loss；此纯文本配方与 total_loss 相同 | 9.324590683 |
| `training/lr` | 当前日志步记录的学习率 | 0.000001 |
| `training/grad_norm` | 梯度裁剪入口返回的全局裁剪前范数 | 47.936683655 |
| `training/local_foundation_loss/rank_0/all` | rank0 的 micro loss 按有效 token 加权得到的 step loss，尚未做跨 rank 的 loss 规约 | 8.996722846 |
| `training/grad_norm_local_post_reduce_pre_clip/rank_0/all` | 梯度规约完成、裁剪之前，rank0 本地梯度分片的 L2 范数；不是全局梯度范数 | 15.715224266 |

最后一项记录的是旧版规约后本地分片范数。`monitor_dev@8c761647` 采集规约前逐参数 micro 梯度，SDK 输出 `training/local_grad_norm/<参数名>/micro_mean` 与 `/micro_max`，控制台合并为一个 `training/local_grad_norm` 对象；采集时机、粒度和汇总方式均已变化，不能将旧值直接改名作为新指标。
`rank_0/all` 表示 rank0 的整体采集范围，不是 module 筛选。Local loss 与全局 loss、local norm 与全局 norm 不要求相等。

### Data：训练工作量与 token 榜单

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

### MoE：逐层 expert 分配负载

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

### Performance、memory 与 timing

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

这些是旧版的主机侧计时，阶段可能嵌套，不能相加当作 step_time。当前代码已删除这些 step 内细粒度计时；数据准备统一为 `data_build`，仅输出各 rank 日志。
