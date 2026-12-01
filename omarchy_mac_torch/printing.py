"""Fast printing of device tensors.

PyTorch formats a tensor's values with per-element ops and `.item()` calls (about 6 per value), and on this device
each `.item()` waits for the GPU: printing a 512-element tensor took ~0.6 s instead of ~10 ms, which made debuggers
(that print every attribute of a tensor) crawl. PyTorch already copies to the CPU before printing for xla / lazy /
ipu / mtia, but that list is hard-coded, so we wrap the value formatter instead. Only tensors printed in full (at most
`PRINT_OPTS.threshold` values, 1000 by default) are copied, which is cheap; larger ones are summarized by PyTorch
(only the edge values are formatted) and keep the normal path. The device / dtype / grad_fn suffixes are added outside
this function from the original tensor, so the output is unchanged.
"""

import torch
import torch._tensor_str as _ts

from omarchy_mac_torch.native import DEVICE

_orig_tensor_str = _ts._tensor_str


def _tensor_str(self, indent):
    if self.device.type == DEVICE and self.numel() <= _ts.PRINT_OPTS.threshold:
        self = self.cpu()
    return _orig_tensor_str(self, indent)


_ts._tensor_str = _tensor_str
