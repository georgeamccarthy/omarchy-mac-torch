struct R { outer: u32, red: u32, inner: u32, xo: u32, oo: u32, scale: f32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
@group(0) @binding(2) var<uniform> r: R;
// mode (p0): 0 sum, 1 max, 2 min; max/min propagate NaN like torch.amax / amin
fn comb(a: f32, b: f32) -> f32 {
  if (r.p0 == 0u) { return a + b; }
  let an = (bitcast<u32>(a) & 0x7fffffffu) > 0x7f800000u; let bn = (bitcast<u32>(b) & 0x7fffffffu) > 0x7f800000u;
  if (an) { return a; }
  if (bn) { return b; }
  return select(min(a, b), max(a, b), r.p0 == 1u);
}
fn ident() -> f32 { return select(select(bitcast<f32>(0x7f800000u), bitcast<f32>(0xff800000u), r.p0 == 1u), 0.0, r.p0 == 0u); }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.x + gid.y * nwg.x * 64u;
  if (i >= r.outer * r.inner) { return; }
  let ou = i / r.inner; let in = i % r.inner;
  var s = ident();
  for (var k = 0u; k < r.red; k++) { s = comb(s, x[r.xo + (ou * r.red + k) * r.inner + in]); }
  o[r.oo + i] = s * r.scale;
}
