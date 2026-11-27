// Fused SGD for one parameter. With GradScaler (flags bit 0 / 1) the gradient is divided by the device grad_scale
// and the update is skipped when found_inf is set, both read on the GPU.
struct H { lr: f32, mom: f32, damp: f32, wd: f32, nesterov: u32, first: u32, maximize: u32, flags: u32 };
struct A { count: u32, po: u32, go: u32, mo: u32, gso: u32, fio: u32, q0: u32, q1: u32 };
@group(0) @binding(0) var<storage, read_write> p: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read_write> m: array<f32>;
@group(0) @binding(3) var<storage, read> gscale: array<f32>;
@group(0) @binding(4) var<storage, read> finf: array<f32>;
@group(0) @binding(5) var<uniform> a: A;
@group(0) @binding(6) var<uniform> h: H;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.x + gid.y * nwg.x * 256u;
  if (i >= a.count) { return; }
  if ((h.flags & 2u) != 0u && finf[a.fio] == 1.0) { return; }
  var gr = g[a.go + i];
  if ((h.flags & 1u) != 0u) { gr = gr / gscale[a.gso]; }
  if (h.maximize == 1u) { gr = -gr; }
  let pv = p[a.po + i];
  gr = gr + h.wd * pv;
  var d = gr;
  if (h.mom != 0.0) {
    var v = gr;
    if (h.first == 0u) { v = h.mom * m[a.mo + i] + (1.0 - h.damp) * gr; }
    m[a.mo + i] = v;
    d = select(v, gr + h.mom * v, h.nesterov == 1u);
  }
  p[a.po + i] = pv - h.lr * d;
}
