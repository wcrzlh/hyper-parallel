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
"""Check tensor ownership and raw pointer preconditions before launching Ascend kernels."""

from __future__ import annotations

from importlib import import_module

import torch  # pylint: disable=forbidden-backend-import


def has_dispatch_mode() -> bool:
    """Treat operator outputs as visible to other owners, e.g. selective checkpointing."""
    # Query this thread's dispatch stack. Autograd can replay on another thread.
    return bool(torch.utils._python_dispatch._get_current_dispatch_mode_stack())


def has_dense_storage(tensor: torch.Tensor) -> bool:
    """Check the full view's backing allocation, including its storage offset.

    Args:
        tensor: A dense tensor about to be consumed by a native kernel.

    Returns:
        Whether the entire contiguous range has allocated storage.
    """
    end = (tensor.storage_offset() + tensor.numel()) * tensor.element_size()
    return tensor.is_contiguous() and end <= tensor.untyped_storage().nbytes() and bool(tensor.data_ptr())


def cube_count() -> int:
    """Query the active device instead of assuming a server's physical core count."""
    # The host-side replay checks are also used without Triton or torch-npu.
    utils = import_module("hyper_parallel.components.functional._triton.gated_delta_net.utils")
    count = utils.get_npu_properties()["num_aicore"]
    if count <= 0:
        raise RuntimeError("Cannot determine the current Ascend device's Cube count")
    return count


def check_storage(*tensors: torch.Tensor | None) -> None:
    """Reject lazy views, padded formats and misaligned pointer offsets."""
    torch_npu = import_module("torch_npu")
    current = torch.npu.current_device()
    for index, tensor in enumerate(tensors):
        if tensor is None:
            continue
        if (
            tensor.device.type != "npu"
            or tensor.device.index != current
            or not has_dense_storage(tensor)
            or tensor.is_neg()
            or tensor.is_conj()
            or tensor.data_ptr() % 32
            or int(torch_npu.get_npu_format(tensor)) not in (0, 2, 30)
        ):
            raise ValueError(f"Expected flat, 32-byte aligned storage on the current NPU for argument {index}")
