# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Compare each dense replacement with its source using synthetic, single-device inputs."""

import argparse
import gc
import json
import math
import statistics
from collections import Counter
from contextlib import ExitStack
from importlib import import_module
from unittest.mock import patch

# This single-NPU benchmark explicitly exercises the Ascend implementation.
import torch  # pylint: disable=forbidden-backend-import
try:
    # Register NPU operators before HP constructs its selective checkpoint policy.
    import torch_npu
except ModuleNotFoundError as exc:
    if exc.name != "torch_npu":
        raise
    torch_npu = None

from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeAttention,
    Qwen3_5MoeGatedDeltaNet,
    Qwen3_5MoeRMSNorm,
)

from hyper_parallel.components.losses.chunked_cross_entropy import chunked_cross_entropy
from hyper_parallel.components.modules.gdn_triton import TritonGDN
from hyper_parallel.core.activation_memory.api import checkpoint
from hyper_parallel.core.optimizer.adamw import adamw
from hyper_parallel.distributed.activation_checkpoint import make_selective_checkpoint_context_fn
from hyper_parallel.models.qwen3_6_moe import attention, replacements
from hyper_parallel.models.qwen3_6_moe.dispatch import collect_dispatch
from hyper_parallel.models.qwen3_6_moe.geometry import MAX_SEQUENCE, MIN_SEQUENCE, aligned_length

_SEQUENCE = 49152
_VOCAB = 248320
_CASES = ("rms", "qnorm", "gdn", "gqa", "gqa_cached", "ce")
_ATTENTION_CASES = ("gqa", "gqa_cached")
_OPTIONS = {
    "amsgrad": False,
    "beta1": 0.9,
    "beta2": 0.95,
    "lr": 1e-5,
    "weight_decay": 0.01,
    "eps": 1e-8,
    "maximize": False,
}


def _build(name):
    config = Qwen3_5MoeTextConfig.from_dict(
        {
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "attention_dropout": 0.0,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
        }
    )
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        if name == "gdn":
            layer = Qwen3_5MoeGatedDeltaNet(config, 0)
            replace = replacements.dense_gdn
        elif name in _ATTENTION_CASES:
            layer = Qwen3_5MoeAttention(config, 3)
            replace = replacements.causal_gqa
        elif name == "ce":
            layer = torch.nn.Linear(2048, _VOCAB, bias=False)
            replace = replacements.chunk_loss_head
        else:
            layer = Qwen3_5MoeRMSNorm(256 if name == "qnorm" else 2048)
            replace = replacements.dense_rms_norm
    layer.bfloat16().to_empty(device="npu").train()
    _init_weights(layer, name)
    reference = TritonGDN(module=layer) if name == "gdn" else layer
    options = {"cache_attention": True, "cache_budget_mib": 3456} if name == "gqa_cached" else {}
    optimized = replace(module=layer, **options)
    if any(p is not q for p, q in zip(reference.parameters(), optimized.parameters(), strict=True)):
        raise AssertionError("The replacement changed parameter identity")
    return reference, optimized


@torch.no_grad()
def _init_weights(layer, name):
    for key, param in layer.named_parameters():
        if "_norm" in key or name in ("rms", "qnorm"):
            param.normal_(std=0.01)
        elif key.endswith(("norm.weight", "dt_bias")):
            param.fill_(1.0)
        elif key.endswith("A_log"):
            param.uniform_(0.0, 2.0)
        else:
            param.normal_(std=0.02)


def _data(name, ce_tokens, sequence=_SEQUENCE, batch_size=1):
    def _normal(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="npu")

    if name == "ce":
        labels = torch.randint(_VOCAB, (1, ce_tokens), device="npu")
        labels[:, ::7] = -100
        labels[:, 1] = _VOCAB - 1
        return _normal(1, ce_tokens, 2048).requires_grad_(), torch.tensor(0.125, device="npu"), labels

    if name == "qnorm":
        x = _normal(batch_size, sequence, 16, 512)[..., :256]
    else:
        x = _normal(batch_size, sequence, 2048)
    rope = None
    if name in _ATTENTION_CASES:
        positions = torch.arange(sequence, device="npu")[:, None]
        phase = positions * (1e7 ** (-torch.arange(0, 64, 2, device="npu").float() / 64))[None]
        angles = torch.cat((phase, phase), -1)[None]
        rope = angles.cos().bfloat16(), angles.sin().bfloat16()
    return x.requires_grad_(), _normal(*x.shape), rope


def _evaluate(name, layer, x, extra):
    if name == "gdn":
        return checkpoint(layer, x, use_reentrant=False, context_fn=make_selective_checkpoint_context_fn())
    if name == "ce":
        loss = getattr(layer, "_hp_chunked_cross_entropy", chunked_cross_entropy)
        return loss(x, extra, layer.weight, chunk_size=2048)
    if name == "gqa_cached":
        return checkpoint(layer, x, position_embeddings=extra, attention_mask=None, use_reentrant=False)[0]
    if name == "gqa":
        return layer(x, position_embeddings=extra, attention_mask=None)[0]
    return layer(x)


def _run(name, layer, inputs):
    x, dy, extra = inputs
    layer.zero_grad(set_to_none=True)
    x.grad = None
    begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    torch.npu.synchronize()
    begin.record()
    y = _evaluate(name, layer, x, extra)
    y.backward(dy)
    end.record()
    torch.npu.synchronize()
    grads = {key: p.grad for key, p in layer.named_parameters()}
    if x.grad is None or any(g is None for g in grads.values()):
        raise AssertionError(f"{name} is missing a gradient")
    return (y.detach(), x.grad, grads), begin.elapsed_time(end)


def _count_calls(stack, name):
    # Count only on the first untimed pair. Fail if the supported shape fell back.
    package = "hyper_parallel.models.qwen3_6_moe._npu"
    targets = {}
    if name in (*_ATTENTION_CASES, "qnorm", "rms", "gdn"):
        targets["norm"] = (import_module(f"{package}.norm")._RMSNorm, "forward")
    if name in _ATTENTION_CASES:
        targets["prefix"] = (attention._CausalAttention, "backward")
        targets["pack"] = (attention, "_by_kv_head")
    if name == "gqa_cached":
        targets["compute"] = (attention, "_prefix_attention")
        targets["visits"] = (attention, "_attention_values")
    if name == "gdn":
        gdn = import_module(f"{package}.gdn")
        targets["inverse"] = (gdn.inverse._gram, "run")
        targets["recurrence"] = (gdn._DeltaRule, "forward")
        targets["reverse"] = (gdn._DeltaRule, "backward")
    if name == "ce":
        targets["ce"] = (import_module(f"{package}.vocab").ChunkLoss, "forward")
    counts = Counter()
    for tag, (obj, attr) in targets.items():
        original = getattr(obj, attr)

        def _counted(*args, _call=original, _key=tag, **kwargs):
            counts[_key] += 1
            return _call(*args, **kwargs)

        wrapper = staticmethod(_counted) if isinstance(obj, type) else _counted
        stack.enter_context(patch.object(obj, attr, wrapper))
    return counts, set(targets)


def _check_dispatch(name, side, counts, paths):
    if set(counts) != (paths if side else set()):
        raise AssertionError(f"{name} dispatch mismatch on side {side}, observed {counts}")
    if not side:
        return
    expected = {
        "gdn": {"recurrence": 2, "inverse": 1},
        "gqa": {"prefix": 1, "pack": 5},
        "gqa_cached": {"prefix": 1, "pack": 5, "visits": 2, "compute": 1},
    }.get(name, {})
    for path, value in expected.items():
        if counts[path] != value:
            raise AssertionError(f"{name} expected {path} to run {value} times, observed {counts}")


def _bench(name, layers, inputs, samples):
    times = [[], []]
    strides = [[], []]

    def _inspect(side):
        def _project(_module, _args, output):
            if output.requires_grad:
                output.register_hook(lambda grad: strides[side].append(grad.stride()[1:]))

        return _project

    for index in range(samples + 2):
        for side in (0, 1) if index % 2 == 0 else (1, 0):
            with ExitStack() as stack:
                if index == 0:
                    counts, paths = _count_calls(stack, name)
                    if name == "gdn":
                        stack.enter_context(layers[side].in_proj_qkv.register_forward_hook(_inspect(side)))
                values, elapsed = _run(name, layers[side], inputs)
            del values
            if index == 0:
                _check_dispatch(name, side, counts, paths)
            if index >= 2:
                times[side].append(elapsed)
    if name == "gdn" and (len(strides[0]) != 1 or strides[0] != strides[1]):
        raise AssertionError(f"GDN QKV gradient GEMM layout mismatch: {strides}")
    return {
        "reference_ms": statistics.median(times[0]),
        "optimized_ms": statistics.median(times[1]),
        "reference_samples_ms": times[0],
        "optimized_samples_ms": times[1],
    }


def _chunks(tensor):
    return tensor.flatten().split(1 << 23)


def _metric(left, right):
    left, right = left.float(), right.float()
    if not left.numel():
        return left.new_tensor([0.0, 0.0, 0.0, 1.0])
    count = (left != right).float().sum()
    # Squaring small AdamW moments in FP32 can turn a real mismatch
    # into two zero sums. Scale before subtraction to also avoid overflow.
    scale = torch.maximum(left.abs().amax(), right.abs().amax())
    scale = scale.masked_fill(scale == 0, 1.0)
    left, right = left / scale, right / scale
    return torch.stack(((left - right).square().sum(), left.square().sum(), count, scale))


def _record(report, kind, key, parts, tol=0.01):
    # Restore the original energy of each chunk in host double precision.
    # Averaging chunk errors would overweight nearly zero fragments.
    rows = torch.stack(parts).tolist()
    delta = math.fsum(diff * scale**2 for diff, _, _, scale in rows)
    base = math.fsum(norm * scale**2 for _, norm, _, scale in rows)
    count = sum(changes for _, _, changes, _ in rows)
    relative = math.sqrt(delta / base) if base else (math.inf if count else 0.0)
    if not all(map(math.isfinite, (delta, base, relative))) or relative > tol:
        raise AssertionError(f"{kind}/{key} relative L2 {relative} exceeds {tol}")
    report["max_rel_l2"][kind] = max(report["max_rel_l2"].get(kind, 0.0), relative)
    report["changed_elements"] += int(count)


def _compare(report, kind, left, right, tol=0.01):
    if left.shape != right.shape or left.dtype != right.dtype:
        raise AssertionError(f"{kind} changed shape or dtype")
    pairs = zip(_chunks(left), _chunks(right), strict=True)
    _record(report, kind, kind, [_metric(x, y) for x, y in pairs], tol)


def _check_large_decay(report, sequence):
    # Every visible off-diagonal term underflows, every masked exponent
    # would overflow. Only the diagonal dot product (128 / 32**2) survives.
    gdn = import_module("hyper_parallel.models.qwen3_6_moe._npu.gdn")
    seq = aligned_length(sequence)
    q = torch.full((1, gdn._HEADS, seq, gdn._WIDTH), 1 / 32, device="npu", dtype=torch.bfloat16)
    value = torch.randn_like(q)
    state = q.new_zeros(1, gdn._HEADS, seq // gdn._CHUNK, gdn._WIDTH, gdn._WIDTH)
    steps = torch.arange(1, gdn._CHUNK + 1, dtype=torch.float32, device="npu")
    gate = (-1000 * steps).repeat(1, gdn._HEADS, seq // gdn._CHUNK)
    actual = gdn._readout(q, q, value, state, gate)
    expected = (value.float() * (0.125 / math.sqrt(128))).bfloat16().transpose(1, 2)
    _compare(report, "large_decay", expected, actual)


def _check_ignored_rows(report, layers):
    # A one-token tail, an in-vocabulary ignore index, then both vocabulary edges.
    x = torch.randn(1, 33, 2048, device="npu", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.empty((1, 33), dtype=torch.long, device="npu")
    loss = layers[1]._hp_chunked_cross_entropy
    weight = layers[0].weight
    # Also ignore class zero, the column used for the compact NLL reduction.
    for index, all_ignored in ((1234, True), (1234, False), (0, False)):
        labels.fill_(index)
        if not all_ignored:
            labels[:, 1::2] = _VOCAB - 1
            labels[:, 0] = 0
        reference = chunked_cross_entropy(x, labels, weight, chunk_size=16, ignore_index=index)
        actual = loss(x, labels, weight, chunk_size=16, ignore_index=index)
        _compare(report, "masked_loss", reference, actual, tol=0.001)
        dx, dw = torch.autograd.grad(reference, (x, weight))
        gx, gw = torch.autograd.grad(actual, (x, weight))
        _compare(report, "masked_input_grad", dx, gx)
        _compare(report, "masked_weight_grad", dw, gw)
        del dx, dw, gx, gw


def _initial_state(layer):
    state = {}
    for key, param in layer.named_parameters():
        # A float() cast aliases an existing FP32 parameter. Both variants
        # share the module, so even FP32 masters must have private storage.
        master = param.detach().to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
        state[key] = (master, torch.zeros_like(master), torch.zeros_like(master))
    return state


def _step(layer, state, name, inputs):
    # The two wrappers share parameter objects but never share FP32 update history.
    with torch.no_grad():
        for key, p in layer.named_parameters():
            p.copy_(state[key][0])
    (y, dx, grads), _ = _run(name, layer, inputs)
    norms = [torch.stack([v.float().square().sum() for v in _chunks(g)]).sum().sqrt() for g in grads.values()]
    return y, dx, grads, torch.stack(norms).norm()


def _adam_step(weights, first, second, raw, clip, step):
    grad = raw.float() * clip
    before = weights.clone()
    adamw([weights], [grad], [first], [second], [], step, **_OPTIONS)
    return raw, grad, first, second, weights - before, weights


def _check_updates(report, states, grads, norms, step):
    # Bound the temporary comparison buffers even for the full 248,320-way projection.
    factors = [(1.0 / (norm + 1e-6)).clamp(max=1.0) for norm in norms]
    fields = ("raw_grad", "clipped_grad", "first_moment", "second_moment", "update", "master")
    for key in grads[0]:
        parts = {label: [] for label in fields}
        tensors = [t for state, side in zip(states, grads, strict=True) for t in (*state[key], side[key])]
        for chunks in zip(*map(_chunks, tensors), strict=True):
            left = _adam_step(*chunks[:4], factors[0], step)
            right = _adam_step(*chunks[4:], factors[1], step)
            for label, a, b in zip(fields, left, right, strict=True):
                parts[label].append(_metric(a, b))
        for label in fields:
            _record(report, label, key, parts[label])


def _qualify(name, layers, args, stats=None):
    states = [_initial_state(layer) for layer in layers]
    report = {"max_rel_l2": {}, "changed_elements": 0}
    for step in range(1, args.steps + 1):
        torch.manual_seed(args.seed + step)
        inputs = _data(name, args.ce_tokens, args.seq_len, args.batch_size)
        sides = [_step(m, s, name, inputs) for m, s in zip(layers, states, strict=True)]
        ys, dx, grads, norms = zip(*sides, strict=True)
        _compare(report, "output", *ys, tol=0.001 if name == "ce" else 0.01)
        _compare(report, "input_grad", *dx)
        _compare(report, "grad_norm", *norms)
        del sides, inputs, ys, dx
        _check_updates(report, states, grads, norms, step)
        del grads, norms
        if stats is not None:
            _check_coverage(name, stats.summary(), step)
    return report


def _check_coverage(name, dispatch, steps):
    # Every requested path must actually run at each step. Unguarded training
    # can silently fall back on every call while still passing numerics.
    if name in _ATTENTION_CASES:
        visits = 2 if name == "gqa_cached" else 1
        expected = {"gqa": visits, "qnorm": visits, "kv_group": 1}
        if visits == 2:
            expected["fa_cache"] = 1
    else:
        expected = {name: 2 if name == "gdn" else 1}
    for key, visits in expected.items():
        counts = dispatch.get(key, {})
        if counts.get("hits") != visits * steps or counts.get("fallbacks"):
            raise AssertionError(f"{name} expected {visits * steps} hits for {key}, got {counts}")


def _case(name, args):
    torch.manual_seed(args.seed)
    layers = _build(name)
    elapsed = _bench(name, layers, _data(name, args.ce_tokens, args.seq_len, args.batch_size), args.samples)
    for layer in layers:
        layer.zero_grad(set_to_none=True)
    with collect_dispatch() as stats:
        result = _qualify(name, layers, args, stats)
    dispatch = stats.summary()
    result.update(
        seq_len=args.ce_tokens if name == "ce" else args.seq_len,
        batch_size=args.batch_size,
        steps=args.steps,
        dispatch=dispatch,
    )
    if name == "gdn":
        _check_large_decay(result, args.seq_len)
    if name == "ce":
        _check_ignored_rows(result, layers)
    print(json.dumps({"case": name, **elapsed, **result}, allow_nan=False), flush=True)


def main() -> None:
    """Measure synthetic training blocks on one NPU. Fail on missed dispatch or drift."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", choices=_CASES, nargs="+", default=_CASES)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=36001)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seq-len", type=int, help="Dense sequence length (2048..65536, default 49152)")
    parser.add_argument("--batch-size", type=int, default=1, help="Only independent norm probes support batch > 1")
    parser.add_argument("--ce-tokens", type=int, help="Override CE length (defaults to explicit seq-len or 4097)")
    args = parser.parse_args()
    if args.ce_tokens is None:
        args.ce_tokens = 4097 if args.seq_len is None else args.seq_len
    if args.seq_len is None:
        args.seq_len = _SEQUENCE
    if min(args.steps, args.samples) < 1:
        parser.error("steps and samples must be positive")
    if not MIN_SEQUENCE <= args.seq_len <= MAX_SEQUENCE or not 2 <= args.ce_tokens <= MAX_SEQUENCE:
        parser.error("seq-len must be 2048..65536 and ce-tokens must be 2..65536")
    if args.batch_size < 1 or (args.batch_size != 1 and set(args.cases) - {"rms", "qnorm"}):
        parser.error("batch-size must be positive and must be 1 outside the norm probes")
    if torch_npu is None:
        parser.error("torch-npu is required to run the device probes")
    torch.npu.set_device(args.device)
    torch.npu.config.allow_internal_format = False
    torch.use_deterministic_algorithms(True)
    print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(), vars(args), flush=True)
    for name in args.cases:
        _case(name, args)
        gc.collect()
        torch.npu.empty_cache()


if __name__ == "__main__":
    main()
