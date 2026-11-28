"""Record per-step wall-clock times of nanoGPT GPT-2 124M training (batch 4 x 128 tokens, AdamW) on the CPU and the GPU.
usage: record_gpt2.py /path/to/nanoGPT cpu|gpu [steps]   (writes the "gpt2" entry of docs/timings.json)"""
import json, pathlib, sys, time, torch

sys.path.insert(0, sys.argv[1]); dev_name = sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 8
if dev_name == "gpu":
    import omarchy_mac_torch; omarchy_mac_torch.tune_cpu(); dev = "omarchy_mac_torch"
else:
    torch.set_num_threads(4); dev = "cpu"
from model import GPT, GPTConfig
torch.manual_seed(0)
m = GPT(GPTConfig(block_size=1024, vocab_size=50304, n_layer=12, n_head=12, n_embd=768, dropout=0.0, bias=True)).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=6e-4)
x, y = torch.randint(0, 50304, (4, 128)).to(dev), torch.randint(0, 50304, (4, 128)).to(dev)
def step():
    _, loss = m(x, y); opt.zero_grad(); loss.backward(); opt.step(); return loss
for _ in range(2): float(step())
t0 = time.perf_counter(); ts, losses = [], []
for _ in range(steps):
    losses.append(float(step())); ts.append(time.perf_counter() - t0)
out = pathlib.Path(__file__).resolve().parents[2] / "docs" / "timings.json"
data = json.loads(out.read_text())
data.setdefault("gpt2", {})[dev_name] = {"batch": 4, "shape": [128], "step_end_seconds": ts, "loss": losses}
out.write_text(json.dumps(data, indent=1))
print(f"gpt2 {dev_name}: {steps} steps in {ts[-1]:.2f}s = {ts[-1] / steps * 1000:.0f} ms/step")
