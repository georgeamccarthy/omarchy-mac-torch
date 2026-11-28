// Sum / max / min over the middle dim of (outer, red, inner) when inner is wide: neighbouring threads take neighbouring
// columns, so loads coalesce (reduce_wg strides by `inner` across a workgroup). 16 columns x 16 row lanes per workgroup.
struct R { outer: u32, red: u32, inner: u32, xo: u32, oo: u32, scale: f32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
@group(0) @binding(2) var<uniform> r: R;
fn comb(a: f32, b: f32) -> f32 {
  if (r.p0 == 0u) { return a + b; }
  let an = (bitcast<u32>(a) & 0x7fffffffu) > 0x7f800000u; let bn = (bitcast<u32>(b) & 0x7fffffffu) > 0x7f800000u;
  if (an) { return a; }
  if (bn) { return b; }
  return select(min(a, b), max(a, b), r.p0 == 1u);
}
fn ident() -> f32 { return select(select(bitcast<f32>(0x7f800000u), bitcast<f32>(0xff800000u), r.p0 == 1u), 0.0, r.p0 == 0u); }
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let col = wg.x * 16u + lid.x;   // wg.y: outer index
  var s = ident();
  if (col < r.inner) {
    let base = r.xo + wg.y * r.red * r.inner + col;
    for (var k = lid.y; k < r.red; k += 16u) { s = comb(s, x[base + k * r.inner]); }
  }
  part[lid.y * 16u + lid.x] = s;
  workgroupBarrier();
  for (var h = 8u; h > 0u; h = h / 2u) {
    if (lid.y < h) { part[lid.y * 16u + lid.x] = comb(part[lid.y * 16u + lid.x], part[(lid.y + h) * 16u + lid.x]); }
    workgroupBarrier();
  }
  if (lid.y == 0u && col < r.inner) { o[r.oo + wg.y * r.inner + col] = part[lid.x] * r.scale; }
}
