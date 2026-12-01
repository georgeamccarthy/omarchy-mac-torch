"""PyTorch on Apple Silicon GPUs under Linux (Omarchy), via the Honeykrisp Vulkan driver. See README.md.

    import omarchy_mac_torch            # registers the "omarchy_mac_torch" device
    model = model.to("omarchy_mac_torch")
    omarchy_mac_torch.accelerate(model)  # optional: fused conv/BN/ReLU/pool stacks
"""

from omarchy_mac_torch import native as _native  # registers the device (C++ backend)
from omarchy_mac_torch import optim as _optim  # noqa: F401  (fused optimizers by default)
from omarchy_mac_torch import debug
from omarchy_mac_torch import compile as _compile  # noqa: F401  (torch.compile(model, backend="omarchy_mac_torch"))
from omarchy_mac_torch import printing as _printing  # noqa: F401  (print device tensors via the CPU)
from omarchy_mac_torch.native import (DEVICE, FALLBACKS, empty_cache, memory_allocated, memory_reserved,
                                      set_queue_depth, synchronize, validate_kernels)
from omarchy_mac_torch.stacks import FusedSequential, accelerate
from omarchy_mac_torch.utils import tune_cpu


def _check_autograd_engine():
    """PyTorch's autograd engine creates its per-device worker queues once per process, at the first backward(),
    for the backends registered at that moment. If a backward already ran before this import (a long-lived notebook
    kernel, say), there is no queue for this device and every backward on it fails an internal assert
    (`device_ready_queues_.size()`). Probe once, and if so run backward on the calling thread instead, which needs
    no per-device queue. Restarting the process brings back the normal path."""
    import warnings

    import torch

    try:
        torch.zeros((), device=DEVICE, requires_grad=True).backward()
    except RuntimeError as exc:
        if "device_ready_queues_" not in str(exc):
            raise
        torch._C._set_multithreading_enabled(False)
        warnings.warn("omarchy_mac_torch was imported after autograd had already run in this process, so backward() "
                      "now runs on the calling thread. Import omarchy_mac_torch before any backward(), or restart "
                      "the process, to get the normal path back.", stacklevel=3)


_check_autograd_engine()

__version__ = "0.2.0"
__all__ = ["DEVICE", "FALLBACKS", "FusedSequential", "accelerate", "debug", "empty_cache", "memory_allocated",
           "memory_reserved", "set_queue_depth", "synchronize", "tune_cpu", "validate_kernels"]
