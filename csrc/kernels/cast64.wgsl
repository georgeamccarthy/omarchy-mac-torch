// float32 <-> float64 conversion of a contiguous tensor with integer arithmetic only (WGSL has no f64):
// mode 0: f32 -> f64 (exact), mode 1: f64 -> f32 (round to nearest even, subnormals, overflow to inf).
// f64 values are (lo, hi) word pairs. Offsets in elements.
struct S { n: u32, mode: u32, so: u32, p0: u32 };
@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read_write> o: array<u32>;
@group(0) @binding(2) var<uniform> s: S;
fn f32_to_f64(b: u32) -> vec2<u32> {
  let sign = b & 0x80000000u;
  let e = (b >> 23u) & 255u;
  var m = b & 0x7fffffu;
  if (e == 255u) { return vec2<u32>(m << 29u, sign | 0x7ff00000u | (m >> 3u)); }      // inf / NaN (payload kept)
  if (e == 0u) {
    if (m == 0u) { return vec2<u32>(0u, sign); }
    var k = 0u;                                                                           // subnormal: normalize
    loop { if ((m & 0x800000u) != 0u) { break; } m = m << 1u; k += 1u; }
    m = m & 0x7fffffu;
    let e64 = 1u + 1023u - 127u - k;
    return vec2<u32>(m << 29u, sign | (e64 << 20u) | (m >> 3u));
  }
  let e64 = e + 1023u - 127u;
  return vec2<u32>(m << 29u, sign | (e64 << 20u) | (m >> 3u));
}
fn f64_to_f32(lo: u32, hi: u32) -> u32 {
  let sign = hi & 0x80000000u;
  let e = (hi >> 20u) & 0x7ffu;
  let mhi = hi & 0xfffffu;
  if (e == 0x7ffu) {
    if ((mhi | lo) == 0u) { return sign | 0x7f800000u; }
    return sign | 0x7fc00000u | (mhi << 3u) | (lo >> 29u);                               // NaN, quiet
  }
  if (e == 0u) { return sign; }                                                           // f64 subnormal: below f32 range
  let e32 = i32(e) - 1023 + 127;
  if (e32 >= 255) { return sign | 0x7f800000u; }
  // 53-bit significand (implicit bit set) as (lo, hi); drop `sh` bits with round to nearest even
  let fhi = mhi | 0x100000u;
  var sh = 29u;
  if (e32 <= 0) { sh = 29u + u32(1 - e32); }
  if (sh >= 54u) { return sign; }                                                         // below half the smallest subnormal
  var mant: u32; var rem_hi: u32; var rem_lo: u32; var half_hi: u32; var half_lo: u32;
  if (sh < 32u) {
    mant = (lo >> sh) | (fhi << (32u - sh));
    rem_lo = lo & ((1u << sh) - 1u); rem_hi = 0u;
    half_lo = 1u << (sh - 1u); half_hi = 0u;
  } else {
    let t = sh - 32u;
    mant = fhi >> t;
    rem_lo = lo; rem_hi = select(fhi & ((1u << t) - 1u), 0u, t == 0u);
    if (t == 0u) { half_lo = 0x80000000u; half_hi = 0u; } else { half_lo = 0u; half_hi = 1u << (t - 1u); }
  }
  let above = rem_hi > half_hi || (rem_hi == half_hi && rem_lo > half_lo);
  let tie = rem_hi == half_hi && rem_lo == half_lo;
  if (above || (tie && (mant & 1u) == 1u)) { mant += 1u; }
  if (e32 <= 0) { return sign | mant; }                         // subnormal (a carry into 2^23 encodes the smallest normal)
  return sign | ((u32(e32 - 1) << 23u) + mant);                 // implicit bit carries into the exponent (and on to inf)
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.x + gid.y * nwg.x * 256u;
  if (i >= s.n) { return; }
  let j = s.so + i;
  if (s.mode == 0u) { let r = f32_to_f64(x[j]); o[2u * i] = r.x; o[2u * i + 1u] = r.y; }
  else { o[i] = f64_to_f32(x[2u * j], x[2u * j + 1u]); }
}
