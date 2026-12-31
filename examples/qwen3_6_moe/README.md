# Qwen3.6-35B-A3B训练启动教程

## 1. 实测环境

硬件：8 卡 Ascend 910B3。

| 组件 | 实测版本 |
| --- | --- |
| Python | 3.11.15 |
| CANN | 9.1.0 |
| PyTorch | 2.9.0 |
| torch-npu | 2.9.0.post6 |
| Triton-Ascend | 3.2.1 |
| Transformers | 5.13.0 |
| Tokenizers | 0.22.2 |
| Datasets | 4.0.0 |
| Hugging Face Hub | 1.22.0 |
| TorchData | 0.11.0 |
| Pandas / PyArrow | 3.0.3 / 24.0.0 |
| NumPy | 1.26.4 |
| Safetensors | 0.8.0 |
| PyYAML | 6.0.3 |
| psutil / tqdm | 7.2.2 / 4.70.0 |

高性能算子依赖 Triton-Ascend 和 torch-npu，相关软件版本需要匹配。

安装与上述实测环境一致的算子相关 Python 包：

```bash
python3 -m pip install \
  --index-url=https://repo.huaweicloud.com/repository/pypi/simple \
  torch==2.9.0 torch-npu==2.9.0.post6
python3 -m pip install \
  --index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi \
  triton-ascend==3.2.1
```

图文配置还需要 Torchvision，`AutoProcessor` 初始化其视频处理器时也会检查该依赖，
即使训练样本只有图片。对上述 PyTorch 2.9.0 环境安装对应的 CPU wheel：

```bash
python3 -m pip install --no-deps torchvision==0.24.0 \
  --index-url=https://download.pytorch.org/whl/cpu
```

版本对应关系见 [PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/#v290)。

## 2. 模型与数据

准备 Hugging Face 格式的 `Qwen/Qwen3.6-35B-A3B` 权重，以及 conversation JSONL 数据。每行至少包含
一个 `messages` 字段：

```json
{"messages":[{"role":"user","content":"你好"},{"role":"assistant","content":"你好！"}]}
```

示例使用 Decif-30k conversation 数据集，通过 tokenizer 自带的 chat template 在线完成模板渲染和
tokenization。`max_seq_len` 为 4096，`micro_batch_size` 为 1，`global_batch_size` 为 8。

## 3. 单机 8 卡启动

[`launch_1node_8dies.sh`](launch_1node_8dies.sh) 使用 `torchrun` 启动 8 个进程，并接受
`--section.field=value` 形式的配置覆盖。先设置模型、tokenizer 和数据路径：

```bash
cd /path/to/hyper-parallel
source /home/chaoran/cann/cann-9.1.0/set_env.sh

export MODEL_DIR=/path/to/Qwen3.6-35B-A3B
export TRAIN_JSONL=/path/to/train.jsonl
mkdir -p outputs/qwen3_6_moe/logs
```

### FSDP

```bash
bash examples/qwen3_6_moe/launch_1node_8dies.sh \
  --model.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.model_assets.tokenizer.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.data_path="$TRAIN_JSONL" \
  --training.train_iters=100 \
  --accelerator.cp_size=1 \
  --accelerator.ep_size=1 \
  --fsdp_config.dp_shard_size=8 \
  --fsdp_config.edp_shard_size=1 \
  2>&1 | tee outputs/qwen3_6_moe/logs/fsdp.log
```

### FSDP + CP

```bash
bash examples/qwen3_6_moe/launch_1node_8dies.sh \
  --model.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.model_assets.tokenizer.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.data_path="$TRAIN_JSONL" \
  --training.train_iters=100 \
  --accelerator.cp_size=2 \
  --accelerator.ep_size=1 \
  --fsdp_config.dp_shard_size=8 \
  --fsdp_config.edp_shard_size=1 \
  2>&1 | tee outputs/qwen3_6_moe/logs/fsdp_cp.log
```

### FSDP + CP + EP

```bash
bash examples/qwen3_6_moe/launch_1node_8dies.sh \
  --model.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.model_assets.tokenizer.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.data_path="$TRAIN_JSONL" \
  --training.train_iters=100 \
  --accelerator.cp_size=2 \
  --accelerator.ep_size=2 \
  --fsdp_config.dp_shard_size=8 \
  --fsdp_config.edp_shard_size=4 \
  2>&1 | tee outputs/qwen3_6_moe/logs/fsdp_cp_ep.log
```

不复制 expert 参数时，应满足
`ep_size × edp_shard_size = world_size / pp_size`。当前为单个 pipeline stage，因此右侧就是
`world_size`：8 卡配置使用 `ep_size=2`、`edp_shard_size=4`。

## 4. Loss 曲线对比

![Qwen3.6 MoE FSDP、CP 与 EP 的 100-step loss 曲线](loss_comparison.png)

性能与显存参考如下。步时统计使用 steps 11–100 的平均值；online 样本长度不同，单步耗时会有波动。

| 方案 | 平均 step time | 最大已分配显存 |
| --- | ---: | ---: |
| FSDP + CP + EP | 7.853 s | 45.61 GB |

## 5. 多模态单机 8 卡参考

[`launch_vlm_1node_8dies.sh`](launch_vlm_1node_8dies.sh) 加载
[`train_online_vlm.yaml`](../../hyper_parallel/models/qwen3_6_moe/recipes/train_online_vlm.yaml)。

先 source CANN 并激活安装了本仓库的 Python 环境，再运行：

```bash
python -m pip install -e .
python -m pip install pyarrow Pillow
export MODEL_DIR=/path/to/Qwen3.6-35B-A3B
bash examples/qwen3_6_moe/launch_vlm_1node_8dies.sh \
  --model.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.model_assets.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.data_path=/path/to/messages.jsonl
```

## 6. 图文 MTP 联合训练

GQA 和 MLA 共用 [`train_online_vlm_mtp.yaml`](../../hyper_parallel/models/qwen3_6_moe/recipes/train_online_vlm_mtp.yaml)。
可以直接使用这份配置启动训练，也可以按以下差异修改第 5 节的
[`train_online_vlm.yaml`](../../hyper_parallel/models/qwen3_6_moe/recipes/train_online_vlm.yaml)。

### 6.1 模型

保留 `build_qwen_vlm` 入口，设置 `use_mtp: true` 构建 MTP 层。省略该字段时默认关闭 MTP。

```diff
 model:
   _target_: hyper_parallel.models.qwen3_5_moe.adapter.vlm.build_qwen_vlm
+  use_mtp: true
   pretrained_model_name_or_path: /path/to/model
```

MTP 层沿用主干的全注意力结构，使用独立权重。

### 6.2 数据与损失

沿用原有的图文样本、`dataset` 和 `AutoProcessorTransform`，无需在数据中预生成 MTP 标签。
在 `dataloader.get_batch` 下增加 `runtime_input_adapter`，让它在 CP 切分前按完整序列生成预测目标。

```diff
   get_batch:
     _target_: hyper_parallel.models.qwen3_5_moe.vlm_cp.QwenVLMParallelBatch
     sequence_alignment: 128
+    runtime_input_adapter:
+      _target_: hyper_parallel.models.qwen3_5_moe.adapter.mtp_data.QwenMTPRuntime
+      depth: 1
+      labels_are_shifted: false
```

- `depth: 1` 对应示例权重中的一层 MTP。在位置 `t`，主干预测 `t+1`，MTP 预测 `t+2`。
  被屏蔽或越过序列末尾的目标用 `-100` 忽略。
- `labels_are_shifted: false` 表示图文标签尚未移位。请显式设置为 `false`，
  否则适配器默认按已移位标签处理，图文训练会在初始化时报错。

在原有 `loss_fn` 下增加正数权重 `mtp_loss_weight`。主任务和 MTP 分别按有效目标数求平均，
示例中的总损失为 `主损失 + 0.3 × MTP 辅助损失`。

```diff
 loss_fn:
   _target_: hyper_parallel.components.losses.ChunkedCausalLMLoss
   chunk_size: 1024
+  mtp_loss_weight: 0.3
```

### 6.3 并行与算子替换

保持原有 `accelerator` 和 `fsdp_config` 不变。以下修改都在 `plan_overrides` 列表中，保留主干的所有规则。

**所有使用 GroupedExperts 的场景（含纯 FSDP）**：扩展已有的专家替换规则，让 MTP 和主干使用相同的专家实现。
这条规则不依赖 EP。纯 FSDP 无需额外替换 MTP 的 `forward`。

```diff
-  - match: "model.language_model.layers.*.mlp.experts"
+  - match: ["model.language_model.layers.*.mlp.experts", "mtp.layers.*.mlp.experts"]
     replace:
       kind: module
       source_type: transformers.models.qwen3_5_moe.modeling_qwen3_5_moe.Qwen3_5MoeExperts
       exact_type: true
       implementation:
         _target_: hyper_parallel.components.modules.GroupedExperts
```

**启用 EP 或 CP 时**，在列表末尾追加以下两条条件规则。可以在同一份配置里保留两条规则，
运行时按并行策略分别生效。

- EP（`ep_size > 1`）替换 MTP 的 `mlp.forward`，让 MoE 按专家并行策略分发和计算 token。
- CP（`cp_size > 1`）替换 MTP 的 `self_attn.forward`，使用 Ulysses 上下文并行。
  MTP 只使用全注意力，无需为它添加主干的 `linear_attn` 规则。
- FSDP + CP + EP 同时使用两条规则，示例中 `cp_size` 和 `ep_size` 均为 2。

```diff
   - match: "model.language_model.layers.*.self_attn.forward"
     when: cp
     replace:
       kind: method
       implementation: hyper_parallel.distributed.context_parallel.wrappers.sdpa_hf_ulysses_cp_wrapper
+  - match: "mtp.layers.*.mlp.forward"
+    when: ep
+    replace:
+      kind: method
+      implementation:
+        _target_: hyper_parallel.models.qwen3_5_moe.adapter.distributed.expert_parallel.qwen3_5_moe_ep_compute_fn
+        use_grouped_gemm: true
+  - match: "mtp.layers.*.self_attn.forward"
+    when: cp
+    replace:
+      kind: method
+      implementation: hyper_parallel.distributed.context_parallel.wrappers.sdpa_hf_ulysses_cp_wrapper
```

### 6.4 单机 8 卡启动

```bash
export MODEL_DIR=/path/to/model
CONFIG_FILE=hyper_parallel/models/qwen3_6_moe/recipes/train_online_vlm_mtp.yaml \
bash examples/qwen3_6_moe/launch_vlm_1node_8dies.sh \
  --model.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.model_assets.pretrained_model_name_or_path="$MODEL_DIR" \
  --dataset.data_path=/path/to/messages.jsonl
```

### 6.5 可选的 2K 至 64K GQA 训练优化

[算子替换配置](gqa_npu_overrides.yaml)用于 Qwen3.6-35B-A3B GQA，保持原配方默认行为。
适用范围为 BF16、单样本、实际序列长度 2,048 至 65,536（含两端）、SDPA 因果注意力、无 dropout、无 KV 缓存、
无 packing、TP/CP/PP 均为 1 的 eager 训练。MLA 不使用这份配置。

| 计算段 | 处理方式 |
| --- | --- |
| GDN | 合并卷积、SiLU 和 Q/K 归一化的数据搬运，按实际长度计算每个头的跨度，在反向窗口间连续传递状态梯度。保留 FP32 三角求解的舍入顺序。卷积反向按通道写回，使 QKV 权重梯度的矩阵乘沿用 HP 的输入布局。选择性重计算时只保存求逆结果的下三角块，重放复用它们。 |
| 普通 RMSNorm | 融合前向和逐行反向，奇数行保持双行分块，在权重梯度归约前去掉补位。 |
| 分块交叉熵 | 主干和 MTP 共享词表头。按行分批做 FP32 log-softmax，融合标签取值、忽略行和梯度写回。用单列目标对数概率执行原生 NLL 求和，保持原词表梯度累加顺序。 |
| GQA Q-Norm | 处理切分门控后的非连续 Q 视图，保留原 K-Norm。 |
| GQA 因果前缀 | 前向每块最多 4,096 个查询，长度达到 32K 时改为每块 2,048 个查询，只读取截至块末尾的 K/V。从位置 0 划分，短块放在序列末尾，使用右对齐因果掩码。 |
| FA 结果缓存 | 按层打开 `cache_attention`。仅保留注意力输出和两份 FP32 Softmax 统计量。HP 重放时重新生成 Q/K/V，跳过 FA 前向。 |
| GQA 反向 | 确定性模式将共享一个 KV 头的 8 个 Q 头放在同一组。两组一次提交给 CANN，保留每组完整序列的归约顺序。普通模式沿用 BSND。 |

主干隐藏维为 2,048，GDN 的 K/V 头数为 16/32、头维为 128，GQA 的 Q/KV 头数为 16/2、头维为 256。
CE 支持未分片的 248,320 词表和 1 至 2,048 的分块大小。实际序列长度由批次决定，
仅设置 `max_seq_len` 不能保证命中优化。GDN 和 GQA 要求单样本。序列超出范围、有显式掩码或
有 packing 标记时，相应模块回到原实现。两个独立归一化入口支持多个样本，元素总数须小于 2³¹。
这不改变 VLM 训练配方的单样本限制。GDN 将末尾补到 128 的倍数，补位使用零更新、零对数衰减，
返回前裁去补位。读出按实际长度合并独立头的提交，临时空间不超过 88 MiB。
反向按照原序列长度归约卷积权重梯度。
卷积输入梯度按通道写回。实际长度能被 2,048 整除时，两种梯度复用同一份转置结果，
分别在两个流上计算，返回前进行同步。其余长度按补齐后的整块计算，再裁回实际长度。
同一 NPU 上两个调用流并发提交原生卷积权重梯度可能触发设备超时。
这两种路径共用一个按设备记录的完成事件，切换调用流时只等待上次权重梯度。
该保护只覆盖本替换内部的调用，外部并发的同类原生算子仍需由调用方安排依赖。
GDN 融合会直接读取卷积和门控归一化的权重。如果子模块使用前反向钩子、自定义前向或非零填充模式，
则保留原有的模块调用，避免跳过参数加载、输出变换或梯度处理。
替换前若发现目标实例已有自定义 `forward` 或 `_hf_hook`，则保留原实例并记录模块路径。
只有 Q-Norm 被包装时，仍可替换外层 GQA，归一化继续执行原调用。
每头最多暂存两个 48 块的窗口，
一个块含 64 个 token。首个时间段不足一窗时，反向最后处理这段。
只支持一阶梯度。使用当前 NPU 上的普通稠密存储，内核入口会拒绝不安全的存储偏移和布局。

`cache_attention` 默认关闭。它使用 HP 非重入式重计算上下文，按一次前向及其重放管理缓存，
不跨微批、层或 MTP 复用。若同一层在一个区域内被多次调用，重放时按调用顺序取回。
在 HP 重计算区域外调用时没有缓存。训练时须保持重放的输入与调用顺序一致，不支持原地修改缓存输出。
在 HP 重入式区域的前向和重放中均跳过 FA 缓存，标记为 `reentrant`。这样可以避免内层
非重入式区域在两次执行时归属不同，导致共享层取到另一次调用的结果。
HP 在一次重放结束后释放缓存。保留计算图并再次求梯度时会重新计算 FA。
若调用处有 `TorchDispatchMode`（如算子级选择性重计算），则由该模式管理算子重放，
不再额外跳过 FA 调用。此时 CE 也会将梯度写入独立缓冲区，防止覆盖已保存的投影结果。
当 `TorchFunctionMode` 或张量子类可以拦截 `F.linear` 时，CE 同样使用独立梯度缓冲区。
额外缓冲区最多占一个 BF16 词表分块，2,048 个 token、248,320 个词表项时约为 970 MiB。
不要将此开关当作推理用的 KV cache，也无需打开全模型的 `selective` 策略。
为启用缓存的各层设置相同的 `cache_budget_mib`，按本进程本设备上仍由重计算区域持有的结果计费。
每次前向按三个张量的实际字节数决定是否保留，重放时沿用该决定。超出预算时仅重算该次 FA。
省略预算表示不限制，设为 0 时全部重算。预算只覆盖保留结果，不包含反向临时工作区或分配器预留。
每个 token 保留 9,216 字节。在 3,456 MiB 预算下，若有 10 个主干候选层同时等待重放，
32K 可保留 10 层，48K 保留 8 层，64K 保留 6 层。多微批交错时以实际在途结果为准。

设置 `HP_QWEN36_DISPATCH=1` 后，进程正常退出时向标准错误输出每个 rank 的命中数、调用数和回退原因。
进程汇总包含 `collect_dispatch()` 区间内的事件。嵌套采集时，单个事件只进入最内层的局部统计。
`fa_cache` 在重放时计一次命中或预算拒绝。未启用或处在重计算区域外时，前向记为 `disabled` 或
`no_checkpoint`。重放期间因算子分派模式、缓存已释放、底层存储不足而重算时，分别记为
`dispatch_mode`、`released`、`storage`。重计算区域内 `inference_mode` 分支的结果不缓存，记为 `inference`。
`kv_group` 按实际反向调用计数。没有选中的模块不会产生记录。

#### 在单卡上核对精度和耗时

安装匹配设备的 CANN 工具包、算子包、torch-npu 和 Triton-Ascend，加载 CANN 环境。
单卡对照使用 CANN 9.0.0、PyTorch 2.10.0、torch-npu 2.10.0.post2、Triton-Ascend 3.2.1、
Transformers 5.13.0。新增内核由 Triton-Ascend 在首次使用时编译，GQA 调用 CANN 自带的
`npu_fusion_attention` 和 `npu_fusion_attention_grad`。无需自编译扩展或预制二进制文件。
切换芯片或软件版本后使用新的可写缓存目录。

在仓库根目录运行[合成数据对照脚本](tools/verify_gqa_npu.py)，无需模型文件或训练数据。

```bash
python -m pip install --no-deps -e .
export FLA_USE_FAST_OPS=0 TRITON_AUTOTUNE_PARALLEL_COMPILE=0
export TRITON_CACHE_DIR="$(mktemp -d)"
for s in 2048 4096 4097 8192 16384 32768 49152 65536; do
  python examples/qwen3_6_moe/tools/verify_gqa_npu.py --seq-len "$s" --ce-tokens "$s" --samples 7 --steps 10 || exit 1
done
python examples/qwen3_6_moe/tools/verify_gqa_npu.py --cases rms qnorm --seq-len 2048 --batch-size 2
```

脚本在预热时检查实际内核调用，预热两次后交替测量原实现和替换实现，输出前反向设备耗时中位数和原始样本（毫秒）。
`dispatch` 单列各精度步骤中替换实现的实际调用次数、命中率和回退原因。GQA 包含回放时，每步进入两次前向。
`--seq-len` 控制各训练模块及词表头，`--ce-tokens` 可单独覆盖词表头长度。
GDN 包含选择性重计算，GQA 已包含 Q-Norm。默认 CE 使用 4,097 个 token 检验不足一个分块的尾部。
`gqa` 比较不重算的完整注意力模块。`gqa_cached` 对两侧都应用 HP 整层重计算，
检查优化侧两次进入前向、一次实际计算 FA、一次共享 KV 反向。精度验证开启确定性算法。
计时以外，脚本还核对 GDN 的 QKV 投影收到的上游梯度布局、大衰减下的有限性和解析值，以及 CE 全忽略、非默认忽略值与词表边界。
精度对照使用相同初值和输入、分别维护的 FP32 主权重及 AdamW 状态。
CE 标量相对误差上限为 0.1%，其他输出、梯度、更新量和优化器状态的逐张量相对 L2 上限为 1%。
基准为零时要求结果也为零。出现非有限值、未命中预期内核或超限时脚本失败。

#### 接入现有 MTP 配方

下例用于 40 层、每 4 层使用一次 GQA 的主干和 1 层 MTP。保留专家等其他规则。
32 个 FSDP rank 各累积 32 个微批。先核对每卡可用显存、样本有效长度以及数据路径。
单卡算子对照不覆盖多机训练。若模型的层分配不同，请按实际模块名调整匹配列表。
下例将 10 个主干 GQA 列为候选，MTP 不缓存。预算覆盖 8 个同时在途的 48K 结果。
修改序列长度时同时调整样本、图文占位和显存预算，保持原有数据加载器的对齐要求。

```bash
python - <<'PY'
from copy import deepcopy
from pathlib import Path
import yaml

base = Path("hyper_parallel/models/qwen3_6_moe/recipes/train_online_vlm_mtp.yaml")
cfg = yaml.safe_load(base.read_text())
source = Path("examples/qwen3_6_moe/gqa_npu_overrides.yaml")
entries = yaml.safe_load(source.read_text())["plan_overrides"]
gqa = next(e for e in entries if e["replace"]["implementation"]["_target_"].endswith(".causal_gqa"))
names = [f"model.language_model.layers.{i}.self_attn" for i in range(3, 40, 4)]
cache_count = len(names)
assert 0 <= cache_count <= len(names)
gqa["match"] = names[cache_count:] + ["mtp.layers.*.self_attn"]
if cache_count:
    cached = deepcopy(gqa)
    cached["match"] = names[:cache_count]
    cached["replace"]["implementation"].update(cache_attention=True, cache_budget_mib=3456)
    entries.append(cached)
rules = cfg["plan_overrides"]
old = [item for item in rules if item["match"] == entries[0]["match"]]
assert len(old) == 1 and old[0]["replace"]["implementation"]["_target_"].endswith(".TritonGDN")
cfg["plan_overrides"] = entries + [item for item in rules if item not in old]
cfg["accelerator"].update(cp_size=1, ep_size=1)
cfg["fsdp_config"].update(dp_shard_size=32, edp_shard_size=32)
cfg["training"].update(global_batch_size=1024, micro_batch_size=1)
cfg["activation_checkpoint"]["mode"] = "full"
cfg["loss_fn"]["chunk_size"] = 2048
cfg["dataset"]["data_transform"]["max_seq_len"] = 49152  # 上限，实际命中以模块输入为准
Path("gqa_48k.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
```

在每台机器上准备同一份配置及模型、数据路径。两机各 16 个 rank 时，分别设置 `NODE_RANK` 为 0 和 1，
将 `MASTER_ADDR` 设为首台机器的通信地址。沿用单卡对照的算子环境变量，在各节点使用本地缓存。

```bash
torchrun --nnodes=2 --nproc-per-node=16 --node-rank="${NODE_RANK}" \
  --master-addr="${MASTER_ADDR}" --master-port=29500 \
  --module scripts.train_vl gqa_48k.yaml \
  --model.pretrained_model_name_or_path="${MODEL_DIR}" \
  --dataset.model_assets.pretrained_model_name_or_path="${MODEL_DIR}" \
  --dataset.data_path="${DATA_PATH}"
```

同策略对照时保留以上并行度、数据和重计算设置，只将 `plan_overrides` 恢复为原配方条目。
单独评估缓存收益时保留优化条目并将 `cache_count` 改为 0。
这里保留原配方的 `training.enable_full_determinism: true`。普通模式吞吐对照需要两侧同时关闭此项，
并单列结果。不要将普通模式计时作为确定性模式的精度验证。
