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
"""Order native depthwise filter reductions across GDN callers on each NPU."""

from threading import Lock

import torch  # pylint: disable=forbidden-backend-import

# Keep just the submitting stream and its completion event, never a graph or
# activation. The lock orders host submissions, not execution on the device.
_SUBMIT = Lock()
_LAST = {}


def filter_gradient(features: torch.Tensor, upstream: torch.Tensor) -> torch.Tensor:
    """Compute a four-tap GDN filter gradient in the original HP reduction order.

    Concurrent grouped Conv2DBackpropFilter launches on separate streams can
    time out even with disjoint inputs. Order only these reductions. The
    independent input gradient can still run on its own stream.

    Args:
        features: Original dense projection in batch, token, channel order.
        upstream: Contiguous channel-major cotangent including three zero taps.

    Returns:
        One depthwise filter gradient, allocated on the caller's stream.
    """
    device = features.device.index
    caller = torch.npu.current_stream(device)
    channels = features.size(-1)
    with _SUBMIT:
        previous = _LAST.get(device)
        if previous is not None and previous[0] != caller:
            caller.wait_event(previous[1])
        try:
            return torch.nn.grad.conv1d_weight(
                features.transpose(1, 2), (channels, 1, 4), upstream, padding=3, groups=channels
            )
        finally:
            # Record after the last submitted work even if a later dispatch fails.
            _LAST[device] = caller, caller.record_event()
