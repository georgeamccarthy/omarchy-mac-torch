// Exact float64 reciprocal (correctly rounded, round to nearest even) with 32-bit integer arithmetic, since WGSL has
// no f64. For x = M * 2^(E - 1075) with a 53-bit significand M, 1/x = (2^107 / M) * 2^(968 - E): the quotient Q is
// computed by restoring long division (Q has 55 or 56 bits, the remainder gives the sticky bit), then rounded to 53
// bits, or fewer when the result is subnormal. Elementwise over a contiguous tensor; values are (lo, hi) word pairs.
struct S { n: u32, xo: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read_write> o: array<u32>;
@group(0) @binding(2) var<uniform> s: S;
// 64-bit unsigned helpers on (lo, hi)
fn shl1(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x << 1u, (a.y << 1u) | (a.x >> 31u)); }
fn ge(a: vec2<u32>, b: vec2<u32>) -> bool { return a.y > b.y || (a.y == b.y && a.x >= b.x); }
fn sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { let lo = a.x - b.x; return vec2<u32>(lo, a.y - b.y - select(0u, 1u, a.x < b.x)); }
fn add1(a: vec2<u32>) -> vec2<u32> { let lo = a.x + 1u; return vec2<u32>(lo, a.y + select(0u, 1u, lo == 0u)); }
fn shr(a: vec2<u32>, n: u32) -> vec2<u32> {
  if (n == 0u) { return a; }
  if (n >= 64u) { return vec2<u32>(0u, 0u); }
  if (n >= 32u) { return vec2<u32>(a.y >> (n - 32u), 0u); }
  return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n);
}
fn low_bits(a: vec2<u32>, n: u32) -> vec2<u32> {  // a mod 2^n
  if (n >= 64u) { return a; }
  if (n >= 32u) { return vec2<u32>(a.x, a.y & ((1u << (n - 32u)) - 1u)); }
  return vec2<u32>(a.x & ((1u << n) - 1u), 0u);
}
fn bit(n: u32) -> vec2<u32> {  // 2^n
  if (n >= 32u) { return vec2<u32>(0u, 1u << (n - 32u)); }
  return vec2<u32>(1u << n, 0u);
}
fn recip(lo: u32, hi: u32) -> vec2<u32> {
  let sign = hi & 0x80000000u;
  let e = (hi >> 20u) & 0x7ffu;
  var M = vec2<u32>(lo, hi & 0xfffffu);
  if (e == 0x7ffu) {
    if ((M.x | M.y) != 0u) { return vec2<u32>(lo, hi | 0x80000u); }        // NaN (quiet)
    return vec2<u32>(0u, sign);                                             // 1/inf = 0
  }
  var E = i32(e);
  if (e == 0u) {
    if ((M.x | M.y) == 0u) { return vec2<u32>(0u, sign | 0x7ff00000u); }   // 1/0 = inf
    E = 1;                                                                   // subnormal: normalize
    loop { if ((M.y & 0x100000u) != 0u) { break; } M = shl1(M); E -= 1; }
  } else {
    M.y = M.y | 0x100000u;
  }
  // Q = floor(2^107 / M), remainder R: the dividend is a 1 followed by 107 zeros
  var R = vec2<u32>(0u, 0u); var Q = vec2<u32>(0u, 0u);
  for (var i = 0u; i < 108u; i++) {
    R = shl1(R);
    if (i == 0u) { R.x = R.x | 1u; }
    Q = shl1(Q);
    if (ge(R, M)) { R = sub(R, M); Q.x = Q.x | 1u; }
  }
  let sticky_r = (R.x | R.y) != 0u;
  // Q in [2^54, 2^55]: shift 3 if Q == 2^55 (x a power of two), else 2, to get 53 bits
  var sh = select(2u, 3u, Q.y >= (1u << 23u));
  var be = 2043 - E + i32(sh);                                              // biased exponent of the result
  if (be >= 2047) { return vec2<u32>(0u, sign | 0x7ff00000u); }
  var subn = false;
  if (be <= 0) { sh = sh + u32(1 - be); be = 0; subn = true; }
  if (sh >= 57u) { return vec2<u32>(0u, sign); }                             // Q < 2^56 is below half the smallest subnormal
  var mant = shr(Q, sh);
  let rem = low_bits(Q, sh);
  let half = bit(sh - 1u);
  let above = rem.y > half.y || (rem.y == half.y && rem.x > half.x) || (rem.x == half.x && rem.y == half.y && sticky_r);
  let tie = rem.x == half.x && rem.y == half.y && !sticky_r;
  if (above || (tie && (mant.x & 1u) == 1u)) { mant = add1(mant); }
  if (subn) { return vec2<u32>(mant.x, sign | mant.y); }                     // carry into 2^52 encodes the smallest normal
  // normal: mant in [2^52, 2^53]; field = (be - 1) << 52 plus mant lets the implicit bit carry into the exponent
  let hi_out = (u32(be - 1) << 20u) + mant.y;
  if ((hi_out >> 20u) >= 0x7ffu) { return vec2<u32>(0u, sign | 0x7ff00000u); }
  return vec2<u32>(mant.x, sign | hi_out);
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let i = gid.x + gid.y * nwg.x * 256u;
  if (i >= s.n) { return; }
  let j = s.xo + i;
  let r = recip(x[2u * j], x[2u * j + 1u]);
  o[2u * i] = r.x; o[2u * i + 1u] = r.y;
}
