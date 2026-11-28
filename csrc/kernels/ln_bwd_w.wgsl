// LayerNorm weight and bias gradients in one pass: dg = sum_r dy * (x - mean) * rstd, db = sum_r dy.
// 16 columns x 16 row lanes per workgroup (coalesced loads), then a shared-memory reduction over the row lanes.
struct S { R: u32, D: u32, eps: f32, aff: u32 };
@group(0) @binding(0) var<storage, read> dy: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> mean: array<f32>;
@group(0) @binding(3) var<storage, read> rstd: array<f32>;
@group(0) @binding(4) var<storage, read_write> dg: array<f32>;
@group(0) @binding(5) var<storage, read_write> db: array<f32>;
@group(0) @binding(6) var<uniform> s: S;
var<workgroup> pa: array<f32, 256>;
var<workgroup> pb: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let d = wg.x * 16u + lid.x;
  var a = 0.0; var b = 0.0;
  if (d < s.D) {
    for (var r = lid.y; r < s.R; r += 16u) {
      let g = dy[r * s.D + d];
      a += g * (x[r * s.D + d] - mean[r]) * rstd[r];
      b += g;
    }
  }
  let i = lid.y * 16u + lid.x;
  pa[i] = a; pb[i] = b;
  workgroupBarrier();
  for (var h = 8u; h > 0u; h = h / 2u) {
    if (lid.y < h) { pa[i] += pa[i + h * 16u]; pb[i] += pb[i + h * 16u]; }
    workgroupBarrier();
  }
  if (lid.y == 0u && d < s.D) { dg[d] = pa[lid.x]; db[d] = pb[lid.x]; }
}
