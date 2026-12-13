"""Ops whose dispatch grid grows with batch x pixels (or rows), at sizes past WebGPU's 65535 workgroups per dimension,
forward and backward vs the CPU. Each of these used to abort the process (a wgpu panic at submit time) or fall back.
Conv tiles are forced to bm = 16 (the tile that overflows first) through the tuning cache, so the folded (y, z) grid
is exercised whatever the autotuner would pick; the forced entries are not saved to ~/.cache."""
import atexit, copy, torch, torch.nn as nn, torch.nn.functional as F, omarchy_mac_torch
from omarchy_mac_torch import native

D = "omarchy_mac_torch"
torch.set_num_threads(4)
torch.manual_seed(0)
atexit.unregister(native._save_tuning)
failed = []


def err(a, b):
    return ((a - b.detach().cpu()).abs().max() / (a.abs().max() + 1e-9)).item()


def report(name, errs, tol=1e-4):
    ok = all(e < tol for e in errs.values())
    print(f"{name}: " + "  ".join(f"{k} {v:.1e}" for k, v in errs.items()) + ("" if ok else "  MISMATCH"), flush=True)
    if not ok:
        failed.append(name)


def force_bm16(kind, n, ci, co, h, w, ks, stride, pad):
    oh, ow = (h + 2 * pad - ks) // stride + 1, (w + 2 * pad - ks) // stride + 1
    key = ",".join(map(str, (kind, n, ci, co, h, w, oh, ow, ks, stride, pad)))
    native.core.tune_load({key: (2, 1.0)})  # gemm.TILES[2] = (16, 256, 4, 4)


def conv_case(name, n, ci, co, h, ks, stride, pad, force=True):
    if force:
        for kind in (0, 1, 5):
            force_bm16(kind, n, ci, co, h, h, ks, stride, pad)
    ref = nn.Conv2d(ci, co, ks, stride=stride, padding=pad)
    mod = copy.deepcopy(ref).to(D)
    x = torch.randn(n, ci, h, h, requires_grad=True)
    xa = x.detach().to(D).requires_grad_()
    out_r, out_a = ref(x), mod(xa)
    g = torch.randn_like(out_r)
    out_r.backward(g)
    out_a.backward(g.to(D))
    report(name, {"fwd": err(out_r, out_a), "dx": err(x.grad, xa.grad), "dw": err(ref.weight.grad, mod.weight.grad),
                  "db": err(ref.bias.grad, mod.bias.grad)})


# the reported crash (default autotuning, which tries the bm = 16 tile): 2500 x 28 x 28 = 1.96M output pixels
m = nn.Conv2d(1, 16, 3, padding=1)
x = torch.randn(2500, 1, 28, 28)
with torch.no_grad():
    report("repro conv 2500x1x28x28 (autotuned)", {"fwd": err(m(x), m.to(D)(x.to(D)))})
conv_case("conv 2500x1x28x28 -> 16, bm 16", 2500, 1, 16, 28, 3, 1, 1)               # forward + grad input fold into z
conv_case("conv 8000x1x28x28 -> 16 stride 2, bm 16", 8000, 1, 16, 28, 3, 2, 1)       # strided grad input, per phase
conv_case("conv 1x512x3x3 -> 4096 (grad weight 18.9M)", 1, 512, 4096, 3, 3, 1, 1, False)  # split-K reduce > 65535*256

# a fused conv / BN+ReLU stack (native plan), train-mode forward + backward and eval forward
force_bm16(0, 2500, 1, 16, 28, 28, 3, 1, 1)
force_bm16(1, 2500, 1, 16, 28, 28, 3, 1, 1)
ref = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
mod = copy.deepcopy(ref).to(D)
x = torch.randn(2500, 1, 28, 28, requires_grad=True)
xa = x.detach().to(D).requires_grad_()
out_r, out_a = ref(x), mod(xa)
g = torch.randn_like(out_r)
out_r.backward(g)
out_a.backward(g.to(D))
ref.eval(); mod.eval()
with torch.no_grad():
    ev = err(ref(x), mod(xa))
report(f"fused stack 2500x1x28x28 ({type(mod).__name__})", {"fwd": err(out_r, out_a), "dx": err(x.grad, xa.grad),
       "dw": err(ref[0].weight.grad, mod[0].weight.grad), "eval": ev})

# a Linear over 1.1M rows (row tiles > 65535 * 16): forward, grad input and grad weight
ref = nn.Linear(8, 4)
mod = copy.deepcopy(ref).to(D)
x = torch.randn(1_100_000, 8, requires_grad=True)
xa = x.detach().to(D).requires_grad_()
out_r, out_a = ref(x), mod(xa)
g = torch.randn_like(out_r)
out_r.backward(g)
out_a.backward(g.to(D))
report("linear 1.1M x 8 -> 4", {"fwd": err(out_r, out_a), "dx": err(x.grad, xa.grad), "dw": err(ref.weight.grad, mod.weight.grad)})

# layer norm over 100k rows (one workgroup per row; used to fall back to the CPU past 65535)
ref = nn.LayerNorm(8)
mod = copy.deepcopy(ref).to(D)
x = torch.randn(100_000, 8, requires_grad=True)
xa = x.detach().to(D).requires_grad_()
out_r, out_a = ref(x), mod(xa)
g = torch.randn_like(out_r)
out_r.backward(g)
out_a.backward(g.to(D))
report("layer norm 100k x 8", {"fwd": err(out_r, out_a), "dx": err(x.grad, xa.grad), "dw": err(ref.weight.grad, mod.weight.grad)})

# column reduction over 1.1M columns, and a transpose copy of 2.2M rows (16-wide / 32-wide tiles per dimension)
x = torch.randn(64, 1_100_000)
report("sum(0) of 64 x 1.1M", {"fwd": err(x.sum(0), x.to(D).sum(0))})
x = torch.randn(2, 2_200_000)
report("transpose copy 2.2M x 2", {"fwd": err(x.t().contiguous(), x.to(D).t().contiguous())}, tol=1e-7)

print("fallbacks:", {str(k): v for k, v in omarchy_mac_torch.FALLBACKS.items()})
if failed:
    raise SystemExit(f"FAILED: {', '.join(failed)}")
print("all ok")
