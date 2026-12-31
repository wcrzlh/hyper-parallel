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
"""Hardware-free contracts for Qwen3.6 dense NPU replacements."""

import copy
import math
import sys
import unittest
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import torch
import yaml
from torch import nn
from torch.overrides import TorchFunctionMode
from transformers import Qwen3_5MoeConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNorm

import hyper_parallel
from hyper_parallel.components.losses.chunked_cross_entropy import chunked_cross_entropy
from hyper_parallel.core.activation_memory import checkpoint
from hyper_parallel.core.activation_memory.policy import CheckpointPolicy
from hyper_parallel.core.activation_memory.recompute_state import create_recompute_contexts
from hyper_parallel.distributed.activation_checkpoint import make_selective_checkpoint_context_fn
from hyper_parallel.models.qwen3_5_moe.adapter.vlm_chunk_loss import _chunk_loss_forward
from hyper_parallel.models.qwen3_5_moe.modeling_mtp import QwenMTPForConditionalGeneration
from hyper_parallel.models.qwen3_6_moe import attention, dispatch, geometry, replacements
from hyper_parallel.models.qwen3_6_moe._npu import conv_grad, storage
from hyper_parallel.models.replacement import apply_module_replacements, compile_module_replacements
from hyper_parallel.trainer.config import PlanOverride, entries_to_module_replacements
from hyper_parallel.trainer.config.resolver import resolve_component
from tests.common.mark_utils import arg_mark


def _rules(cache_attention=False):
    root = Path(hyper_parallel.__file__).resolve().parent.parent
    file = root / "examples" / "qwen3_6_moe" / "gqa_npu_overrides.yaml"
    entries = yaml.safe_load(file.read_text(encoding="utf-8"))["plan_overrides"]
    if cache_attention:
        gqa = next(item for item in entries if item["replace"]["implementation"]["_target_"].endswith(".causal_gqa"))
        gqa["replace"]["implementation"]["cache_attention"] = True
    return entries_to_module_replacements(
        resolve_component(entries, annotation=list[PlanOverride], path="train.plan_overrides")
    )


def _model():
    config = Qwen3_5MoeConfig.from_dict(
        {
            "text_config": {
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 128,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "vocab_size": 128,
                "moe_intermediate_size": 16,
                "shared_expert_intermediate_size": 16,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "mtp_num_hidden_layers": 1,
                "mtp_use_dedicated_embeddings": False,
                "rms_norm_eps": 1e-6,
            },
            "vision_config": {
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 4,
                "out_hidden_size": 32,
            },
        }
    )
    config._attn_implementation = "sdpa"
    return QwenMTPForConditionalGeneration(config)


class _ProjectionCache(TorchFunctionMode):
    """Retain F.linear outputs above the operator dispatch layer for checkpoint replay."""

    def __init__(self) -> None:
        """Retain the actual projection and a value snapshot for each chunk."""
        super().__init__()
        self.saved = []
        self.snapshots = []
        self.reused = 0
        self.replaying = False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is not nn.functional.linear:
            return func(*args, **(kwargs or {}))
        if self.replaying:
            self.reused += 1
            return self.saved[self.reused - 1]
        logits = func(*args, **(kwargs or {}))
        self.saved.append(logits)
        self.snapshots.append(logits.detach().clone())
        return logits

    @contextmanager
    def replay(self) -> Iterator[None]:
        """Reapply the function mode in the backward checkpoint context."""
        self.replaying = True
        with self:
            yield


class TestQwen36Replacements(unittest.TestCase):
    """Check the actual recipe through the generic replacement executor."""

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_cache_is_opt_in_and_scoped_to_replaced_attention(self):
        """Feature: Selective attention result caching.
        Description: The MTP and language decoders can share a layer index.
        Expectation: Distinct keys, original state dict and no cache on the source.
        """
        with torch.device("meta"):
            model = _model()
        original = model.model.language_model.layers[1].self_attn
        keys = tuple(model.state_dict())
        plan = compile_module_replacements(model, _rules(cache_attention=True))
        with patch.object(torch, "npu", SimpleNamespace(is_available=lambda: False), create=True):
            apply_module_replacements(model, plan)
        language = model.model.language_model.layers[1].self_attn
        mtp = model.mtp.layers[0].self_attn
        self.assertIsNotNone(language._hp_fa_cache_key)
        self.assertIsNotNone(mtp._hp_fa_cache_key)
        self.assertIsNot(language._hp_fa_cache_key, mtp._hp_fa_cache_key)
        self.assertFalse(hasattr(original, "_hp_fa_cache_key"))
        self.assertIsNone(replacements.causal_gqa(module=original)._hp_fa_cache_key)
        self.assertEqual(tuple(model.state_dict()), keys)
        with self.assertRaisesRegex(TypeError, "cache_attention"):
            replacements.causal_gqa(module=original, cache_attention="false")

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_cache_replay_isolation_and_mutation(self):
        """Feature: Per-invocation attention cache.
        Description: Use a shared layer twice and interleave two checkpoint invocations.
        Expectation: Replay in FIFO order per layer. Missing or mutated results are rejected.
        """
        key, other = object(), object()
        inputs = [torch.randn(2) for _ in range(4)]

        def _values(query, token=key):
            return attention._attention_values(query, None, None, None, token)[0]

        first, replay_first = create_recompute_contexts()
        second, replay_second = create_recompute_contexts()
        with patch.object(attention, "_prefix_attention", side_effect=lambda q, *_: (2 * q, q + 1, q + 2)) as fa:
            with first:
                _values(inputs[0])
                _values(inputs[1])
                _values(inputs[2], other)
            with second:
                _values(inputs[3])
            with replay_second:
                torch.testing.assert_close(_values(inputs[3]), 2 * inputs[3])
            with replay_first:
                torch.testing.assert_close(_values(inputs[2], other), 2 * inputs[2])
                torch.testing.assert_close(_values(inputs[0]), 2 * inputs[0])
                torch.testing.assert_close(_values(inputs[1]), 2 * inputs[1])
                with self.assertRaisesRegex(RuntimeError, "no matching"):
                    _values(inputs[0])
            self.assertEqual(fa.call_count, 4)
            save, replay = create_recompute_contexts()
            with save:
                _values(inputs[0]).add_(1)
            with self.assertRaisesRegex(RuntimeError, "modified"), replay:
                _values(inputs[0])
            _values(inputs[0])
            self.assertEqual(fa.call_count, 6)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_retained_graph_and_selective_attention_replay(self):
        """Feature: FA result caching alongside HP checkpointing.
        Description: Retain a graph for another backward and mix cached and uncached calls under an operator policy.
        Expectation: Recompute released results and never consume a previous layer's saved operation.
        """
        key = attention.CacheKey(4096)

        def _compute(q, *_):
            # A CPU identity GEMM stands in for the FA op in the policy's FIFO.
            return (q.flatten(0, -2) @ torch.eye(2)).view_as(q), q.clone(), q.clone()

        def _backward(_q, k, v, grad, *_args, **_kwargs):
            return grad, torch.zeros_like(k), torch.zeros_like(v)

        def _policy(_ctx, func, *_args, **_kwargs):
            if func == torch.ops.aten.mm.default:
                return CheckpointPolicy.MUST_SAVE
            return CheckpointPolicy.MUST_RECOMPUTE

        def _layer(x):
            first = attention._CausalAttention.apply(x, x, x, key)
            second = attention._CausalAttention.apply(2 * x, x, x, None)
            return (first.square() + second.square()).sum()

        x = torch.arange(1.0, 5.0).view(1, 1, 2, 2).requires_grad_()
        fake = SimpleNamespace(npu_fusion_attention_grad=_backward)
        with (
            patch.dict(sys.modules, {"torch_npu": fake}),
            patch.object(attention, "_prefix_attention", side_effect=_compute),
            patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False),
            dispatch.collect_dispatch() as counts,
        ):
            out = checkpoint(_layer, x, use_reentrant=False)
            for retain in (True, False):
                (dx,) = torch.autograd.grad(out, x, retain_graph=retain)
                torch.testing.assert_close(dx, 10 * x, rtol=0, atol=0)
            self.assertEqual(counts.summary()["fa_cache"]["hits"], 1)
            out = checkpoint(_layer, x, policy_fn=_policy)
            (dx,) = torch.autograd.grad(out, x)
            torch.testing.assert_close(dx, 10 * x, rtol=0, atol=0)
            self.assertEqual(counts.summary()["fa_cache"]["hits"], 1)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_released_attention_storage(self):
        """Feature: FA replay storage validity.
        Description: Drop a cached allocation without bumping the tensor version, as a storage offload can do.
        Expectation: Rebuild all three tensors instead of handing unallocated memory to a native kernel.
        """
        key = attention.CacheKey(1024)
        x = torch.arange(8.0)
        with patch.object(attention, "_prefix_attention", side_effect=lambda q, *_: (q + 1, q + 2, q + 3)) as fa:
            for index in range(3):
                save, replay = create_recompute_contexts()
                with save:
                    saved = attention._attention_values(x, None, None, None, key)
                saved[index].untyped_storage().resize_(0)
                with replay:
                    result = attention._attention_values(x, None, None, None, key)
                for i, value in enumerate(result, 1):
                    self.assertGreaterEqual(value.untyped_storage().nbytes(), value.numel() * value.element_size())
                    torch.testing.assert_close(value, x + i)
        self.assertEqual(fa.call_count, 6)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_mixed_checkpoint_attention_replay(self):
        """Feature: Shared attention invoked inside and outside a nested checkpoint.
        Description: An inner non-reentrant checkpoint is transparent under the outer no-grad forward.
        Expectation: No result crosses scopes. All three derivatives match, even when the losses coincide.
        """
        key = attention.CacheKey(4096)

        def _compute(q, k, v, _mask):
            return (q + k + v).exp(), q.clone(), k.clone()

        def _backward(_q, _k, _v, grad, *_args, **kwargs):
            # Make the derivative sensitive to the output selected by the replay FIFO.
            return (grad * kwargs["attention_in"],) * 3

        def _inner(q, k, v):
            return attention._CausalAttention.apply(q * 0.5, k, v, key)

        def _outer(q, k, v):
            first = checkpoint(_inner, q, k, v, use_reentrant=False)
            second = attention._CausalAttention.apply(q - 0.25, k * 0.5, -v, key)
            return first.sum() + second.sum()

        inputs = [torch.linspace(i, i + 0.5, 4).view(1, 1, 2, 2).requires_grad_() for i in range(3)]
        q, k, v = inputs
        ref = (q * 0.5 + k + v).exp().sum() + (q - 0.25 + k * 0.5 - v).exp().sum()
        expected = torch.autograd.grad(ref, inputs)
        fake = SimpleNamespace(npu_fusion_attention_grad=_backward)
        with (
            patch.dict(sys.modules, {"torch_npu": fake}),
            patch.object(attention, "_prefix_attention", side_effect=_compute),
            patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False),
        ):
            for reentrant in (False, True):
                with self.subTest(reentrant=reentrant), dispatch.collect_dispatch() as stats:
                    args = [t.detach().requires_grad_() for t in inputs]
                    actual = checkpoint(_outer, *args, use_reentrant=reentrant)
                    actual.backward()
                    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
                    torch.testing.assert_close(tuple(t.grad for t in args), expected, rtol=0, atol=0)
                    cache = stats.summary()["fa_cache"]
                    if reentrant:
                        self.assertEqual(cache["hits"], 0)
                        self.assertIn("reentrant", cache["fallbacks"])
                    else:
                        self.assertGreater(cache["hits"], 0)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_inference_branch_inside_checkpoint(self):
        """Feature: Nested inference without version counters.
        Description: Reuse a layer for a frozen branch and a trainable branch of the same length.
        Expectation: Recompute the frozen result and replay the next cache entry in order.
        """
        key = attention.CacheKey(1024)
        x = torch.arange(8.0)

        def _call():
            with torch.inference_mode():
                frozen = attention._attention_values(x, None, None, None, key)[0]
            active = attention._attention_values(x + 1, None, None, None, key)[0]
            return frozen, active

        save, replay = create_recompute_contexts()
        with (
            patch.object(attention, "_prefix_attention", side_effect=lambda q, *_: (q + 1, q + 2, q + 3)) as fa,
            dispatch.collect_dispatch() as counts,
        ):
            with save:
                first = _call()
            with replay:
                second = _call()
        torch.testing.assert_close(first, second, atol=0, rtol=0)
        self.assertEqual(fa.call_count, 3)
        self.assertEqual(counts.summary()["fa_cache"]["fallbacks"], {"inference": 1})

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_aliases_dispatch_and_scope(self):
        """Feature: Opt-in dense Qwen3.6 replacements.
        Description: No decoder setting leaks to the source, the vision stack or K-Norm.
        Expectation: Keep aliases, shared config and state keys intact.
        """
        with torch.device("meta"):
            model = _model()
        language = model.model.language_model
        old = language.layers[1].self_attn
        keys = tuple(model.state_dict())
        params = {k: id(v) for k, v in model.named_parameters(remove_duplicate=False)}
        plan = compile_module_replacements(model, _rules())
        with patch.object(torch, "npu", SimpleNamespace(is_available=lambda: False), create=True):
            apply_module_replacements(model, plan)
        self.assertEqual(tuple(model.state_dict()), keys)
        self.assertEqual({k: id(v) for k, v in model.named_parameters(remove_duplicate=False)}, params)
        self.assertEqual(language.config._attn_implementation, "sdpa")
        self.assertEqual(model.model.visual.config._attn_implementation, "sdpa")
        self.assertEqual(old.config._attn_implementation, "sdpa")
        new = language.layers[1].self_attn
        self.assertIs(new.k_norm, old.k_norm)
        self.assertIsNot(new.q_norm, old.q_norm)
        self.assertIs(new.q_norm.weight, old.q_norm.weight)
        self.assertEqual(new.config._attn_implementation, replacements._ATTENTION)
        self.assertEqual(model.mtp.layers[0].self_attn.config._attn_implementation, replacements._ATTENTION)
        self.assertTrue(callable(model.lm_head._hp_chunked_cross_entropy))

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_norm_fallback_and_wrong_module(self):
        """Feature: Opt-in dense Qwen3.6 replacements.
        Description: Keep offset semantics on CPU and reject an unrelated norm.
        Expectation: Preserve the offset weights and reject LayerNorm.
        """
        ref = Qwen3_5MoeRMSNorm(16)
        with torch.no_grad():
            ref.weight.uniform_(-0.25, 0.25)
        result = replacements.dense_rms_norm(module=ref)
        x = torch.randn(3, 7, 32, requires_grad=True)[..., ::2]
        y = x.detach().clone().requires_grad_()
        expected, actual = ref(x), result(y)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        source_grads = torch.autograd.grad(expected.sum(), (x, ref.weight))
        actual_grads = torch.autograd.grad(actual.sum(), (y, result.weight))
        torch.testing.assert_close(actual_grads, source_grads, rtol=0, atol=0)
        with self.assertRaisesRegex(TypeError, "Qwen3_5MoeRMSNorm"):
            replacements.dense_rms_norm(module=nn.LayerNorm(16))

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_planner_with_the_npu_gdn_factory(self):
        """Feature: Opt-in dense Qwen3.6 replacements.
        Description: Install the NPU wrapper and exercise the variadic HF contract without a device.
        Expectation: Keep both positional and keyword calls, invoking offload hooks exactly once.
        """
        model = _model()
        source = model.model.language_model.layers[0].linear_attn
        plan = compile_module_replacements(model, _rules())
        with (
            patch.object(torch, "npu", SimpleNamespace(is_available=lambda: True), create=True),
            patch.object(replacements, "import_module") as load,
            patch.object(replacements, "TritonGDN", return_value=copy.copy(source)),
        ):
            apply_module_replacements(model, plan)
        load.assert_called_once_with("hyper_parallel.models.qwen3_6_moe._npu.gdn")
        selected = model.model.language_model.layers[0].linear_attn
        hidden = torch.randn(1, 16, 32)
        torch.testing.assert_close(selected(hidden, None, None), source(hidden_states=hidden))
        hook = Mock()
        with patch.object(selected.conv1d, "_hf_hook", hook, create=True):
            selected(hidden_states=hidden)
        hook.pre_forward.assert_called_once_with(selected.conv1d)
        hook.post_forward.assert_called_once_with(selected.conv1d, ())

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_wrapped_forward_survives_replacement(self):
        """Feature: Preserve instance-level transformations when applying the actual replacement plan.
        Description: The wrapper has the original signature, type and parameters, but doubles the result.
        Expectation: Keep the original module and its bound method, including a nested Q-Norm.
        """
        model = _model()
        layers = model.model.language_model.layers

        def _double(module, x):
            return type(module).forward(module, x) * 2

        def _double_gdn(module, *args, **kwargs):
            return type(module).forward(module, *args, **kwargs) * 2

        norm, query = layers[0].input_layernorm, layers[1].self_attn.q_norm
        gdn = layers[0].linear_attn
        for mod in (norm, query):
            mod.forward = MethodType(_double, mod)
        gdn.forward = MethodType(_double_gdn, gdn)
        inputs = (torch.randn(1, 11, 32), torch.randn(1, 11, 4, 8), torch.randn(1, 11, 32))

        def _evaluate(module, data):
            x = data.detach().requires_grad_()
            y = module(x)
            return y, torch.autograd.grad(y.square().sum(), (x, *module.parameters()))

        expected = [_evaluate(mod, data) for mod, data in zip((norm, query, gdn), inputs, strict=True)]
        plan = compile_module_replacements(model, _rules())
        with (
            patch.object(torch, "npu", SimpleNamespace(is_available=lambda: True), create=True),
            patch.object(replacements, "import_module"),
            patch.object(replacements, "TritonGDN", return_value=copy.copy(gdn)),
        ):
            apply_module_replacements(model, plan)
        selected = (layers[0].input_layernorm, layers[1].self_attn.q_norm, layers[0].linear_attn)
        for old, new, data, ref in zip((norm, query, gdn), selected, inputs, expected, strict=True):
            with self.subTest(original=type(old).__name__, width=data.size(-1)):
                torch.testing.assert_close(_evaluate(new, data), ref, rtol=0, atol=0)
                self.assertIs(new, old)
        self.assertEqual(layers[1].self_attn.config._attn_implementation, replacements._ATTENTION)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_replacements_preserve_forward_proxies(self):
        """Feature: Replacement factories on instances already owned by a wrapper.
        Description: Install each of a bound forward and an offload hook before replacement.
        Expectation: Keep the original owner and its method binding intact.
        """
        with torch.device("meta"):
            model = _model()
        layers = model.model.language_model.layers
        for mod, factory in (
            (layers[0].input_layernorm, replacements.dense_rms_norm),
            (layers[0].linear_attn, replacements.dense_gdn),
            (layers[1].self_attn, replacements.causal_gqa),
            (model.lm_head, replacements.chunk_loss_head),
        ):
            with self.subTest(module=type(mod).__name__):
                with patch.object(mod, "_hf_hook", Mock(), create=True):
                    self.assertIs(factory(module=mod), mod)
                with patch.object(mod, "forward", mod.forward):
                    self.assertIs(factory(module=mod), mod)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_gdn_respects_child_semantics(self):
        """Feature: Fused depthwise convolution and gated normalization.
        Description: Install a hook on each bypassed child and change the convolution padding convention.
        Expectation: Only the unmodified modules without call hooks may use the dense kernel.
        """
        with torch.device("meta"):
            config = _model().config.text_config
            config.hidden_size = 2048
            config.linear_num_key_heads, config.linear_num_value_heads = 16, 32
            config.linear_key_head_dim = config.linear_value_head_dim = 128
            module = replacements.Qwen3_5MoeGatedDeltaNet(config, 0).bfloat16()
        hidden = SimpleNamespace(shape=(1, 2048, 2048), device=SimpleNamespace(type="npu"), dtype=torch.bfloat16)

        def _eligible():
            return replacements._can_fuse_gdn(module, hidden, None, None, {})

        with patch.dict("os.environ", {"FLA_USE_FAST_OPS": "0"}):
            self.assertTrue(_eligible())
            for child in (module.conv1d, module.norm):
                with child.register_forward_hook(lambda _m, _args, out: torch.zeros_like(out)):
                    self.assertFalse(_eligible())
                with child.register_forward_pre_hook(lambda _m, args: args):
                    self.assertFalse(_eligible())
                with child.register_full_backward_hook(lambda _m, grad, _out: grad):
                    self.assertFalse(_eligible())
                with child.register_full_backward_pre_hook(lambda _m, grad: grad):
                    self.assertFalse(_eligible())
                self.assertTrue(_eligible())
            module.conv1d.padding_mode = "reflect"
            self.assertFalse(_eligible())

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_chunk_loss_selective_replay(self):
        """Feature: Selective checkpointing of the vocabulary projection.
        Description: Emulate the raw stores on CPU under HP's alternating matmul policy.
        Expectation: Replayed logits still contain the projection. All gradients match the uncached computation.
        """
        self._check_projection_replay(make_selective_checkpoint_context_fn())

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_chunk_loss_function_replay(self):
        """Feature: Hardware-independent function-level projection caching.
        Description: Reuse the exact same F.linear tensors when HP replays the loss.
        Expectation: Preserve both the saved logits and gradients, including the final short chunk.
        """
        cache = _ProjectionCache()
        self._check_projection_replay(lambda: (cache, cache.replay()))
        self.assertEqual(cache.reused, 3)
        torch.testing.assert_close(cache.saved, cache.snapshots, rtol=0, atol=0)

    def _check_projection_replay(self, context_fn):
        package = "hyper_parallel.models.qwen3_6_moe._npu"
        stores = []

        def _kernel(logp, grad, labels, selected, _rows, _vocab, _block, ignore):
            # Raw stores do not bump the version counter seen by the dispatch mode.
            live = labels != ignore
            target = torch.where(live, labels, 0).long()
            values = logp.gather(1, target[:, None]).flatten()
            stores.append(grad.data_ptr())
            selected.data.copy_(torch.where(live, values, 0.0))
            one_hot = (target[:, None] == torch.arange(logp.size(-1))).to(logp.dtype)
            grad.data.copy_(torch.where(live[:, None], logp.exp() - one_hot, 0.0))

        kernels = SimpleNamespace(_loss_and_grad={(4,): _kernel, (1,): _kernel})
        with patch.dict(sys.modules, {f"{package}.vocab_kernels": kernels}):
            vocab = import_module(f"{package}.vocab")
            x = torch.linspace(-1, 1, 9 * 8).view(1, 9, 8).requires_grad_()
            w = nn.Parameter(torch.linspace(-0.5, 0.5, 16 * 8).view(16, 8))
            y = torch.tensor([[0, 1, -100, 2, 15, 3, 4, 5, 6]])

            def _loss(hidden, weight):
                return vocab.ChunkLoss.apply(hidden, weight, y, 4, -100)

            with patch.object(vocab, "cube_count", return_value=1), patch.object(vocab, "check_storage"):
                with patch.object(vocab, "_tile", wraps=vocab._tile) as tiles:
                    ref = _loss(x, w)
                self.assertEqual(tiles.call_count, 3)
                for call in tiles.call_args_list:
                    self.assertIs(call.args[0], call.args[1])
                expected = torch.autograd.grad(ref, (x, w))
                actual = checkpoint(_loss, x, w, context_fn=context_fn)
                grads = torch.autograd.grad(actual, (x, w))
            self.assertEqual(len(stores), 9)
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
            torch.testing.assert_close(grads, expected, rtol=0, atol=0)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_head_dispatch_and_mask(self):
        """Feature: Opt-in dense Qwen3.6 replacements.
        Description: Use the selected projection only for chunk loss. Ignore masked labels before lookup.
        Expectation: Use the selected head for valid local labels and retain reference gradients.
        """
        original = nn.Linear(8, 17, bias=False)
        head = replacements.chunk_loss_head(module=original)
        self.assertFalse(hasattr(original, "_hp_chunked_cross_entropy"))
        head._hp_chunked_cross_entropy = Mock(wraps=head._hp_chunked_cross_entropy)
        hidden = torch.randn(1, 7, 8, requires_grad=True)
        targets = torch.tensor([[12, -100, 4, 999, 5, 0, 16]])
        mask = torch.tensor([[1, 1, 1, 0, 1, 1, 1]], dtype=torch.bool)
        model = SimpleNamespace(lm_head=head, model=Mock(return_value=SimpleNamespace(last_hidden_state=hidden)))
        output = _chunk_loss_forward(
            model,
            chunk_loss_targets=targets,
            chunk_loss_mask=mask,
            chunk_loss_chunk_size=3,
            chunk_loss_ignore_index=-100,
            output_router_logits=False,
        )
        expected = chunked_cross_entropy(hidden, targets.masked_fill(~mask, -100), original.weight, chunk_size=3)
        self.assertEqual(output.valid_token_count.item(), 5)
        head._hp_chunked_cross_entropy.assert_called_once()
        torch.testing.assert_close(output.loss_sum, expected)
        torch.testing.assert_close(
            torch.autograd.grad(output.loss_sum, (hidden, head.weight)),
            torch.autograd.grad(expected, (hidden, original.weight)),
        )
        with self.assertRaisesRegex(TypeError, "bias-free"):
            replacements.chunk_loss_head(module=nn.Linear(8, 17))

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_mask_dropout_cache_and_packing(self):
        """Feature: Opt-in dense Qwen3.6 replacements.
        Description: These dispatch guards must hold even on a correctly shaped NPU layout.
        Expectation: Skip the optimized kernels for every unsupported contract.
        """
        npu = SimpleNamespace(type="npu")
        q = SimpleNamespace(ndim=4, shape=(1, 16, 49152, 256), device=npu, dtype=torch.bfloat16)
        kv = SimpleNamespace(shape=(1, 2, 49152, 256), device=npu, dtype=q.dtype)
        module = SimpleNamespace(training=True, is_causal=True)
        with (
            patch.object(attention, "sdpa_attention_forward") as fallback,
            patch.object(attention._CausalAttention, "apply") as fast,
        ):
            attention.causal_attention(module, q, kv, kv, None)
            fast.assert_called_once()
            for kwargs in ({"dropout": 0.1}, {"is_causal": False}, {"scaling": 0.5}, {"cu_seq_lens_q": [0, 49152]}):
                attention.causal_attention(module, q, kv, kv, None, **kwargs)
            attention.causal_attention(module, q, kv, kv, torch.zeros(1))
            module.training = False
            attention.causal_attention(module, q, kv, kv, None)
            self.assertEqual(fallback.call_count, 6)
            fast.assert_called_once()
        with torch.device("meta"):
            gdn = _model().model.language_model.layers[0].linear_attn.bfloat16()
        x = SimpleNamespace(shape=(1, 49152, 2048), device=npu, dtype=q.dtype)
        self.assertFalse(replacements._can_fuse_gdn(gdn, x, object(), None, {}))
        self.assertFalse(replacements._can_fuse_gdn(gdn, x, None, None, {"seq_idx": [1]}))

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_48k_prefix_partition(self):
        """Feature: Opt-in dense Qwen3.6 replacements.
        Description: Exercise both the production partition and a short final block.
        Expectation: Cover each query once and never pass future keys.
        """
        bounds = list(attention._prefixes(49152))
        self.assertEqual(len(bounds), 24)
        self.assertEqual(bounds[-1], (0, 2048))
        self.assertEqual(bounds[0], (47104, 49152))
        self.assertEqual(next(attention._prefixes(32767)), (28672, 32767))
        self.assertEqual(next(attention._prefixes(32768)), (30720, 32768))
        self.assertEqual(next(attention._prefixes(32769)), (32768, 32769))
        self.assertEqual(list(attention._prefixes(4100)), [(4096, 4100), (0, 4096)])
        self.assertTrue(all(left[0] == right[1] for left, right in zip(bounds, bounds[1:])))
        self.assertEqual(sum(end - start for start, end in bounds), 49152)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_kv_groups_are_views_of_contiguous_tokens(self):
        """Feature: Shared KV gradient layout.
        Description: Put the batch boundary between whole KV groups, leaving each token in place.
        Expectation: Each KV head sees its eight original Q heads. Contiguous tensors share storage.
        """
        for heads in (2, 16):
            x = torch.arange(11 * heads * 8).reshape(1, 11, heads, 8)
            view = attention._by_kv_head(x)
            self.assertEqual(x.data_ptr(), view.data_ptr())
            self.assertEqual(view.shape, (11, 2, heads * 4))
            for index, block in enumerate(x[0].chunk(2, dim=1)):
                torch.testing.assert_close(view[:, index], block.flatten(1))

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_prefix_gradient_against_dense_attention(self):
        """Feature: Opt-in dense Qwen3.6 replacements.
        Description: Check the tiled forward and a single full backward against a dense FP32 VJP.
        Expectation: Assemble statistics in token order and reduce all shared KV gradients in one call.
        """

        def _dense(q, k, v):
            keys = k.repeat_interleave(8, dim=2)
            values = v.repeat_interleave(8, dim=2)
            raw = torch.einsum("bihd,bjhd->bhij", q, keys) / 16.0
            mask = torch.ones_like(raw, dtype=torch.bool).triu(k.size(1) - q.size(1) + 1)
            return torch.einsum("bhij,bjhd->bihd", raw.masked_fill(mask, -torch.inf).softmax(-1), values)

        def _forward(q, k, v, heads, layout, **options):
            self.assertEqual((heads, layout, options["sparse_mode"]), (16, "BSND", 3))
            ends.append(k.size(1))
            positions = torch.arange(k.size(1) - q.size(1), k.size(1)).float()
            summary = positions[None, None, :, None] + 100 * torch.arange(heads)[None, :, None, None]
            summary = summary.expand(1, heads, -1, 8)
            return _dense(q, k, v), summary, summary + 1

        def _backward(q, k, v, grad, heads, layout, **options):
            self.assertEqual((heads, layout), (8, "SBH") if grouped else (16, "BSND"))
            self.assertEqual(options["sparse_mode"], 2)
            self.assertEqual(q.shape, (11, 2, 64) if grouped else (1, 11, 16, 8))
            self.assertEqual(k.shape, (11, 2, 8) if grouped else (1, 11, 2, 8))
            self.assertEqual(k.shape, v.shape)
            stats = torch.arange(11).float()[None, :] + 100 * torch.arange(16)[:, None]
            stats = stats.reshape(-1, heads, 11, 1).expand(-1, heads, -1, 8)
            torch.testing.assert_close(options["softmax_max"], stats)
            torch.testing.assert_close(options["softmax_sum"], stats + 1)
            with torch.enable_grad():
                inputs = tuple(t.detach().requires_grad_() for t in (q, k, v))
                if grouped:
                    bshd = (x.transpose(0, 1).unflatten(-1, (-1, 8)) for x in inputs)
                    out = _dense(*bshd).transpose(0, 1).flatten(2)
                else:
                    out = _dense(*inputs)
                torch.testing.assert_close(options["attention_in"], out)
                return torch.autograd.grad(out, inputs, grad)

        args = tuple(torch.randn(1, heads, 11, 8, requires_grad=True) for heads in (16, 2, 2))
        reference = _dense(*(x.transpose(1, 2) for x in args))
        dy = torch.randn_like(reference)
        expected = torch.autograd.grad(reference, args, dy)
        for grouped in (False, True):
            for cache in (False, True):
                ends = []
                fake = SimpleNamespace(
                    npu_fusion_attention=_forward, npu_fusion_attention_grad=Mock(side_effect=_backward)
                )
                with (
                    self.subTest(grouped=grouped, cache=cache),
                    patch.dict(sys.modules, {"torch_npu": fake}),
                    patch.object(attention, "_QUERY_TILE", 4),
                    patch.object(torch, "are_deterministic_algorithms_enabled", return_value=grouped),
                    patch.object(attention, "_attention_values", wraps=attention._attention_values) as visits,
                ):
                    key = object() if cache else None
                    out = checkpoint(attention._CausalAttention.apply, *args, key, use_reentrant=False)
                    torch.testing.assert_close(out, reference)
                    torch.testing.assert_close(torch.autograd.grad(out, args, dy), expected, atol=2e-6, rtol=1e-5)
                    self.assertEqual(visits.call_count, 2)
                    self.assertEqual(ends, [11, 8, 4] * (1 if cache else 2))
                    fake.npu_fusion_attention_grad.assert_called_once()

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_native_filter_stream_dependencies(self):
        """Feature: Native filter gradient dependencies.
        Description: Change caller streams on one device and interleave another NPU and a failed launch.
        Expectation: Each new stream waits only for the last reduction on the same device.
        """
        left, right, other = Mock(), Mock(), Mock()
        events = [object() for _ in range(5)]
        left.record_event.side_effect = [events[0], events[1], events[4]]
        other.record_event.return_value = events[2]
        right.record_event.return_value = events[3]
        npu = Mock()
        npu.current_stream.side_effect = [left, left, other, right, left]
        features = Mock()
        features.size.return_value = 8192
        features.device.index = 0
        upstream = object()
        with (
            patch.object(torch, "npu", npu, create=True),
            patch.dict(conv_grad._LAST, clear=True),
            patch.object(torch.nn.grad, "conv1d_weight") as native,
        ):
            for device in (0, 0, 1):
                features.device.index = device
                self.assertIs(conv_grad.filter_gradient(features, upstream), native.return_value)
            left.wait_event.assert_not_called()
            other.wait_event.assert_not_called()
            features.device.index = 0
            native.side_effect = RuntimeError("launch failed")
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                conv_grad.filter_gradient(features, upstream)
            right.wait_event.assert_called_once_with(events[1])
            native.side_effect = None
            conv_grad.filter_gradient(features, upstream)
            left.wait_event.assert_called_once_with(events[3])
            native.assert_called_with(features.transpose.return_value, (8192, 1, 4), upstream, padding=3, groups=8192)
            self.assertEqual(conv_grad._LAST, {0: (left, events[4]), 1: (other, events[2])})

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_projection_grid_and_channel_gradients(self):
        """Feature: Dense GDN projection work distribution.
        Description: Cover supported Vector counts and full and partial channel tiles.
        Expectation: Whole launch waves with no masked channel write or invalid convolution halo.
        """
        for vectors, split in ((40, 5), (44, 11), (48, 3)):
            self.assertEqual(geometry.projection_splits(vectors), split)
            for heads in (16, 32):
                self.assertEqual(heads * split % vectors, 0)
        with self.assertRaises(ValueError):
            geometry.projection_splits(0)
        for length in (2047, 65537):
            with self.assertRaises(ValueError):
                geometry.channel_tile(length)
        for length in (2049, 4095, 4097, 16385, 49151, 49153, 65535):
            self.assertIsNone(geometry.channel_tile(length))
        for length in range(2048, 65537, 2048):
            tile = geometry.channel_tile(length)
            self.assertIn(tile, (2048, 4096))
            self.assertEqual(length % tile, 0)
            last_tap = 8191 * (length + 3) + length - 1 + 3
            self.assertEqual(last_tap + 1, 8192 * (length + 3))

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_sequence_geometry(self):
        """Feature: Variable-length GDN and causal attention.
        Description: Exercise all state window remainders and both sides of the supported interval.
        Expectation: No omitted tokens, duplicate gradients, out-of-range windows or cross-head tile tails.
        """
        for length in (2047, 65537):
            with self.assertRaises(ValueError):
                geometry.aligned_length(length)
        for length in (2048, 2049, 4096, 4097, 8192, 16384, 32768, 49152, 65535, 65536):
            aligned = geometry.aligned_length(length)
            self.assertTrue(0 <= aligned - length < 128)
            self.assertEqual(aligned % 128, 0)
            end = length
            for start, stop in attention._prefixes(length):
                self.assertEqual(stop, end)
                tile = 2048 if length >= 32768 else 4096
                self.assertEqual(start % tile, 0)
                self.assertTrue(0 < stop - start <= tile)
                end = start
            self.assertEqual(end, 0)
        self.assertEqual(geometry.readout_heads(32), 32)
        self.assertEqual(geometry.readout_heads(768), 1)
        for blocks in range(32, 1025, 2):
            group = geometry.readout_heads(blocks)
            self.assertEqual(32 % group, 0)
            self.assertLessEqual(group * blocks, 1024)
            end = blocks
            for start, count in geometry.reverse_windows(blocks):
                self.assertEqual(start + count, end)
                self.assertEqual(count, min(48, end))
                self.assertEqual(32 * count % 16, 0)
                end = start
            self.assertEqual(end, 0)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_length_dispatch_and_scope(self):
        """Feature: Fast-path reporting for variable training shapes.
        Description: Exercise the real dispatch decisions with metadata only, including a nested scope.
        Expectation: Report hits, explicit fallback reasons and independent collectors.
        """
        device = SimpleNamespace(type="npu")
        module = SimpleNamespace(training=True, is_causal=True)
        param = SimpleNamespace(dtype=torch.bfloat16)
        gdn = SimpleNamespace(training=True, conv1d=SimpleNamespace(weight=param), norm=SimpleNamespace(weight=param))
        with (
            patch.object(replacements, "_standard_gdn", return_value=True),
            patch.dict("os.environ", {"FLA_USE_FAST_OPS": "0"}),
            patch.object(attention, "sdpa_attention_forward") as fallback,
            patch.object(attention._CausalAttention, "apply") as fast,
            dispatch.collect_dispatch() as counts,
        ):
            for length in (2047, 2048, 4097, 32768, 49152, 65536, 65537):
                q = SimpleNamespace(ndim=4, shape=(1, 16, length, 256), device=device, dtype=torch.bfloat16)
                kv = SimpleNamespace(shape=(1, 2, length, 256), device=device, dtype=q.dtype)
                x = SimpleNamespace(shape=(1, length, 2048), device=device, dtype=q.dtype)
                attention.causal_attention(module, q, kv, kv, None)
                self.assertEqual(replacements._can_fuse_gdn(gdn, x, None, None, {}), 2048 <= length <= 65536)
            with dispatch.collect_dispatch() as nested:
                x.shape = (2, 4096, 2048)
                self.assertFalse(replacements._can_fuse_gdn(gdn, x, None, None, {}))
            self.assertEqual(nested.summary()["gdn"]["fallbacks"], {"shape": 1})
            self.assertEqual(fast.call_count, 5)
            self.assertEqual(fallback.call_count, 2)
        for op in ("gdn", "gqa"):
            self.assertEqual(
                counts.summary()[op], {"calls": 7, "hits": 5, "hit_rate": 5 / 7, "fallbacks": {"sequence": 2}}
            )

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_dispatch_on_backward_worker(self):
        """Feature: Cross-thread recomputation metrics.
        Description: Record launches from a second thread inside one validation scope.
        Expectation: Count the worker and reject overlapping independent collectors.
        """
        def _overlap():
            with dispatch.collect_dispatch():
                dispatch.record("extra")

        with dispatch.collect_dispatch() as counts, ThreadPoolExecutor(max_workers=1) as worker:
            dispatch.record("gqa")
            worker.submit(dispatch.record, "gqa").result()
            with self.assertRaisesRegex(RuntimeError, "Another thread"):
                worker.submit(_overlap).result()
        self.assertEqual(counts.summary()["gqa"]["hits"], 2)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_process_dispatch_includes_nested_probes(self):
        """Feature: Full-process dispatch totals.
        Description: Run a nested probe with a fallback, then record one call outside the probe.
        Expectation: Each event reaches the process once and only the innermost local collector.
        """
        process = dispatch.DispatchStats()
        with patch.object(dispatch, "_DEFAULT", process):
            with dispatch.collect_dispatch() as outer:
                dispatch.record("gqa")
                with dispatch.collect_dispatch() as inner:
                    dispatch.record("gqa", "mask")
            dispatch.record("gqa")
        self.assertEqual(outer.summary()["gqa"]["calls"], 1)
        self.assertEqual(inner.summary()["gqa"]["fallbacks"], {"mask": 1})
        self.assertEqual(
            process.summary()["gqa"], {"hits": 2, "calls": 3, "hit_rate": 2 / 3, "fallbacks": {"mask": 1}}
        )

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_norm_rechecks_saved_storage(self):
        """Feature: Dense tensor storage safety.
        Description: Truncate a view's last byte and release a saved RMS input without a version change.
        Expectation: The stride and alignment alone cannot authorize a raw kernel launch.
        """
        view = torch.arange(16.0)[8:]
        self.assertTrue(storage.has_dense_storage(view))
        view.untyped_storage().resize_(63)
        self.assertFalse(storage.has_dense_storage(view))

        def _guard(*tensors):
            if any(t is not None and not storage.has_dense_storage(t) for t in tensors):
                raise ValueError("Released storage")

        def _copy(inputs, _weight, _gate, output, *_args):
            output.copy_(inputs)

        package = "hyper_parallel.models.qwen3_6_moe._npu"
        backward = Mock(side_effect=AssertionError("Unexpected launch"))
        kernels = SimpleNamespace(_norm_fwd={(4,): _copy}, _norm_bwd={(4,): backward})
        with patch.dict(sys.modules, {f"{package}.norm_kernels": kernels}):
            norm = import_module(f"{package}.norm")
            with (
                patch.object(norm, "cube_count", return_value=1),
                patch.object(norm, "check_storage", side_effect=_guard),
            ):
                x = torch.ones(2, 2048, dtype=torch.bfloat16, requires_grad=True)
                y = norm.normalize(x, torch.ones(2048, dtype=x.dtype), 1e-6)
                x.untyped_storage().resize_(0)
                with self.assertRaisesRegex(ValueError, "Released storage"):
                    y.backward(torch.ones_like(y))
        backward.assert_not_called()

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_probe_metrics_and_independent_optimizer_history(self):
        """Feature: Qualification of outputs and optimizer states.
        Description: Exercise zero, underflow, large finite and mixed-scale chunks and FP32 parameters.
        Expectation: Keep the same tolerance for all scales, reject nonfinite data and isolate both master copies.
        """
        probe = import_module("examples.qwen3_6_moe.tools.verify_gqa_npu")
        report = {"max_rel_l2": {}, "changed_elements": 0}
        for left, right in ((0.0, 1e-30), (1e-26, 2e-26), (1.0, math.nan), (math.inf, math.inf)):
            with self.subTest(left=left, right=right), self.assertRaises(AssertionError):
                probe._compare(report, "test", torch.tensor(left), torch.tensor(right))
        for value in (0.0, 1e-30, 1e25):
            probe._compare(report, "same", torch.tensor(value), torch.tensor(value))
        chunks = [
            probe._metric(torch.tensor([1e-25]), torch.tensor([2e-25])),
            probe._metric(torch.tensor([1e25]), torch.tensor([1.005e25])),
        ]
        probe._record(report, "mixed", "state", chunks)
        self.assertAlmostEqual(report["max_rel_l2"]["mixed"], 0.005, places=6)
        self.assertEqual(report["changed_elements"], 2)
        layer = nn.Linear(2, 3, bias=False)
        left, right = (probe._initial_state(layer)["weight"][0] for _ in range(2))
        original = layer.weight.detach().clone()
        left.add_(1)
        torch.testing.assert_close(right, original, rtol=0, atol=0)
        torch.testing.assert_close(layer.weight, original, rtol=0, atol=0)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_fa_byte_budget_and_fifo(self):
        """Feature: Per-device live result budget.
        Description: Reuse a layer with unequal lengths and interleave another checkpoint.
        Expectation: Count all three buffers. Rejections retain a FIFO slot. Release on replay.
        """
        small = torch.ones(2)
        large = torch.ones(4)
        limit = 3 * small.numel() * small.element_size()
        key = attention.CacheKey(limit)
        other = attention.CacheKey(limit)

        def _visit(x, token=key):
            return attention._attention_values(x, None, None, None, token)[0]

        with (
            patch.object(attention, "_prefix_attention", side_effect=lambda q, *_: (2 * q, q + 1, q + 2)) as fa,
            dispatch.collect_dispatch() as counts,
        ):
            save, replay = create_recompute_contexts()
            second, replay_second = create_recompute_contexts()
            with save:
                _visit(large)
                _visit(small)
            with second:
                _visit(small, other)
            with replay:
                torch.testing.assert_close(_visit(large), 2 * large)
                torch.testing.assert_close(_visit(small), 2 * small)
            with replay_second:
                _visit(small, other)
            first, last = create_recompute_contexts()
            with first:
                _visit(small, other)
            with last:
                _visit(small, other)
            self.assertEqual(fa.call_count, 6)
        self.assertEqual(
            counts.summary()["fa_cache"], {"calls": 4, "hits": 2, "hit_rate": 0.5, "fallbacks": {"budget": 2}}
        )

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_replay_metadata_and_bad_budget(self):
        """Feature: Safe replay when a layer sees different token lengths.
        Description: Try an invalid byte ceiling and replay with a changed shape or dtype.
        Expectation: Reject invalid budgets at construction and never return stale cached results.
        """
        with torch.device("meta"):
            source = _model().model.language_model.layers[1].self_attn
        for bad in (-1, False, 1.5, "0"):
            with self.assertRaisesRegex(ValueError, "cache_budget_mib"):
                replacements.causal_gqa(module=source, cache_attention=True, cache_budget_mib=bad)
        selected = replacements.causal_gqa(module=source, cache_attention=True, cache_budget_mib=1)
        key = selected._hp_fa_cache_key
        self.assertEqual(key.limit_bytes, 1024**2)
        with patch.object(attention, "_prefix_attention", side_effect=lambda q, *_: (2 * q, q + 1, q + 2)):
            for changed in (torch.ones(3), torch.ones(2).double()):
                save, replay = create_recompute_contexts()
                with save:
                    attention._attention_values(torch.ones(2), None, None, None, key)
                with self.assertRaisesRegex(RuntimeError, "shape, dtype or device"), replay:
                    attention._attention_values(changed, None, None, None, key)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_norm_batch_and_odd_lengths(self):
        """Feature: Variable-size offset norms.
        Description: Supply the odd RMS tail and the sliced Q geometry with fake device metadata.
        Expectation: Both hit for multiple samples. Skip oversized products and out-of-range lengths.
        """
        device = SimpleNamespace(type="npu")
        layer = SimpleNamespace(training=True, weight=SimpleNamespace(dtype=torch.bfloat16), eps=1e-6)

        def _visit(shape):
            x = SimpleNamespace(
                shape=shape, ndim=len(shape), numel=lambda: math.prod(shape), device=device, dtype=torch.bfloat16
            )
            replacements._norm_forward(layer, x)

        with (
            patch.object(replacements, "import_module") as extension,
            patch.object(Qwen3_5MoeRMSNorm, "forward") as fallback,
            dispatch.collect_dispatch() as counts,
        ):
            _visit((3, 4097, 2048))
            _visit((2, 65536, 16, 256))
            _visit((1, 2047, 2048))
            _visit((1, 65537, 16, 256))
            _visit((8, 65536, 16, 256))
            self.assertEqual(extension.return_value.normalize.call_count, 2)
            self.assertEqual(fallback.call_count, 3)
        self.assertEqual(counts.summary()["rms"]["fallbacks"], {"sequence": 1})
        self.assertEqual(counts.summary()["qnorm"]["fallbacks"], {"sequence": 1, "shape": 1})

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard", essential_mark="essential"
    )
    def test_partial_replay_frees_budget(self):
        """Feature: Per-checkpoint attention memory accounting.
        Description: End one replay before the last selected layer and start another invocation.
        Expectation: The abandoned result no longer consumes budget. Zero always forces replay.
        """
        x = torch.ones(1)
        key = attention.CacheKey(12)

        def _use(token):
            return attention._attention_values(x, None, None, None, token)

        with (
            patch.object(attention, "_prefix_attention", side_effect=lambda q, *_: (q + 1, q + 2, q + 3)),
            dispatch.collect_dispatch() as counts,
        ):
            save, replay = create_recompute_contexts()
            with save:
                _use(key)
            with replay:
                pass
            for token in (key, attention.CacheKey(0)):
                save, replay = create_recompute_contexts()
                with save:
                    _use(token)
                with replay:
                    _use(token)
        self.assertEqual(counts.summary()["fa_cache"]["hits"], 1)
        self.assertEqual(counts.summary()["fa_cache"]["fallbacks"], {"budget": 1})
