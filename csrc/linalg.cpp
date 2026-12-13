// mm / addmm / bmm through the register-blocked GEMM template (gemm.py, kind 4), with split-K for skinny shapes.
#include "omt.h"

#include <pybind11/functional.h>

namespace omt {

static py::function g_mm_planner;
struct MmKernel { std::string name; int bm, bn; };
static std::map<std::tuple<bool, bool, int>, MmKernel> g_mm_kernels;

static MmKernel mm_kernel(bool a_kfast, bool b_nfast, int tile) {
  auto key = std::make_tuple(a_kfast, b_nfast, tile);
  auto it = g_mm_kernels.find(key);
  if (it != g_mm_kernels.end()) return it->second;
  py::gil_scoped_acquire gil;
  py::tuple r = g_mm_planner(a_kfast, b_nfast, tile);
  MmKernel k{r[0].cast<std::string>(), r[1].cast<int>(), r[2].cast<int>()};
  g_mm_kernels[key] = k;
  return k;
}

// Matrix-unit GEMM (csrc/kernels/mm_coop.comp, SPIR-V variants mm_coop_<A colmaj><B colmaj>_<cfg>): used when the
// driver exposes cooperative matrices and every dimension, stride and offset is a multiple of 4. Returns false to
// fall back to the WGSL kernel. Small outputs are split along K (partials reduced by mm_reduce).
struct CoopCfg { const char* tag; int bm, bn; };
static const CoopCfg k_coop_cfgs[] = {{"424416", 128, 64}, {"224416", 64, 64}, {"244416", 64, 128}, {"222416", 32, 64},
                                      {"424216", 128, 32}, {"224432", 64, 64}, {"442216", 64, 64}};
static constexpr int kNumCoopCfgs = sizeof(k_coop_cfgs) / sizeof(k_coop_cfgs[0]);
// tile config per GEMM shape: tried once on first use (each candidate timed for ~15 ms) and cached
static std::unordered_map<std::string, int> g_coop_tuned;
static bool g_coop_in_tune = false;
static void coop_launch(const Tensor& a, const Tensor& b, const Tensor* bias, const Tensor& out, int64_t co, int64_t batch,
                        uint32_t bsa, uint32_t bsb, const CoopCfg& cf, bool akf, bool bnf, int64_t lda, int64_t ldb);
static bool mm_coop(const Tensor& a_in, const Tensor& b_in, const Tensor* bias, const Tensor& out, int64_t co,
                    int64_t batch, uint32_t bsa, uint32_t bsb) {
  // The kernel stages A best when m is contiguous and B when n is (a SIMD group reads 512 contiguous bytes; with k
  // contiguous a 16-deep k step reads only 64 bytes per row): k-contiguous operands are transposed first
  // (transpose.wgsl, near copy bandwidth), ~75/N (A) or ~75/M (B) of the GEMM time for up to 2-5x on the GEMM.
  static const bool kTranspose = [] { const char* e = std::getenv("OMT_COOP_TRANSPOSE"); return !(e && e[0] == '0'); }();
  Tensor a = a_in, b = b_in;
  // only for large GEMMs: on GPT-2's 512 x 768..3072 layers the copies and extra launches cost more than they save
  double work = (double)a_in.size(0) * (double)a_in.size(1) * (double)b_in.size(1);
  if (kTranspose && batch == 1 && work >= 1e10 && coop_available()) {
    if (a.stride(1) == 1 && a.stride(0) != 1) a = a.t().contiguous().t();
    if (b.stride(0) == 1 && b.stride(1) != 1) b = b.contiguous();
  }
  int64_t M = a.size(0), K = a.size(1), N = b.size(1);
  auto m4 = [](int64_t v) { return v % 4 == 0; };
  bool akf = a.stride(1) == 1, bnf = b.stride(1) == 1;
  if (!(akf || a.stride(0) == 1) || !(bnf || b.stride(0) == 1)) return false;
  int64_t lda = akf ? a.stride(0) : a.stride(1), ldb = bnf ? b.stride(0) : b.stride(1);
  if (M < 32 || N < 32 || K < 16 || !m4(M) || !m4(N) || !m4(K) || !m4(lda) || !m4(ldb) ||
      !m4(a.storage_offset()) || !m4(b.storage_offset()) || !m4(bsa) || !m4(bsb) || !coop_available())
    return false;
  static const bool kTune = [] { const char* e = std::getenv("OMT_COOP_TUNE"); return !(e && e[0] == '0'); }();
  std::string key = std::to_string(M) + "," + std::to_string(N) + "," + std::to_string(K) + "," + (akf ? "k" : "m") +
                    (bnf ? "n" : "k") + "," + std::to_string(batch) + (bias ? ",b" : "");
  int ci = cdiv(M, 128) * cdiv(N, 64) * batch < 96 ? 1 : 0;  // untuned default: 128x64, or 64x64 for few tiles
  auto it = g_coop_tuned.find(key);
  if (it != g_coop_tuned.end()) ci = it->second;
  else if (kTune && !g_coop_in_tune) {
    g_coop_in_tune = true;
    double best_ms = 1e30;
    for (int c = 0; c < kNumCoopCfgs; c++) {
      auto run = [&] { coop_launch(a, b, bias, out, co, batch, bsa, bsb, k_coop_cfgs[c], akf, bnf, lda, ldb); };
      run();  // warm up (compiles the pipeline)
      sync_all();
      auto t0 = std::chrono::steady_clock::now();
      run();
      sync_all();
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      int reps = (int)std::max(1.0, std::min(8.0, 15.0 / std::max(ms, 0.05)));
      if (reps > 1) {
        auto t1 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; r++) run();
        sync_all();
        ms = std::min(ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / reps);
      }
      if (ms < best_ms) { best_ms = ms; ci = c; }
    }
    g_coop_tuned[key] = ci;
    g_coop_in_tune = false;
  }
  coop_launch(a, b, bias, out, co, batch, bsa, bsb, k_coop_cfgs[ci], akf, bnf, lda, ldb);
  return true;
}

static void coop_launch(const Tensor& a, const Tensor& b, const Tensor* bias, const Tensor& out, int64_t co, int64_t batch,
                        uint32_t bsa, uint32_t bsb, const CoopCfg& cf, bool akf, bool bnf, int64_t lda, int64_t ldb) {
  int64_t M = a.size(0), K = a.size(1), N = b.size(1);
  const CoopCfg* cfg = &cf;
  int64_t tiles = cdiv(M, cfg->bm) * cdiv(N, cfg->bn);
  // split K until there are ~kTarget workgroups (16 cores x a few resident each), keeping slices >= 256 deep
  static const int64_t kTarget = [] { const char* e = std::getenv("OMT_COOP_SPLIT_TARGET"); return e ? std::atoll(e) : 160; }();
  int64_t slices = batch > 1 ? 1 : std::max<int64_t>(1, std::min<int64_t>(cdiv(kTarget, tiles), K / 256));
  int64_t kslice = cdiv(cdiv(K, slices), 16) * 16;
  slices = cdiv(K, kslice);
  std::string name = std::string("mm_coop_") + (akf ? "0" : "1") + (bnf ? "0" : "1") + "_" + cfg->tag;
  uint32_t hb = bias ? 1 : 0, bio = bias ? u(bias->storage_offset()) : 0u;
  const Tensor& bt = bias ? *bias : a;
  if (slices == 1) {
    Buf* pr = uniform({u(M), u(N), u(K), hb, u(a.storage_offset()), u(b.storage_offset()), u(co), bio, u(lda), u(ldb),
                       u(K), 1, bsa, bsb});
    launch(name.c_str(), {bind(a), bind(b), bind(out), bind_buf(pr), bind(bt)}, u(cdiv(N, cfg->bn)), u(cdiv(M, cfg->bm)),
           u(batch));
    return;
  }
  Tensor part = empty_dev({slices * M * N}, at::kFloat);
  Buf* pr = uniform({u(M), u(N), u(K), 0, u(a.storage_offset()), u(b.storage_offset()), 0, 0, u(lda), u(ldb),
                     u(kslice), u(slices), 0, 0});
  launch(name.c_str(), {bind(a), bind(b), bind(part), bind_buf(pr), bind(bt)}, u(cdiv(N, cfg->bn)), u(cdiv(M, cfg->bm)),
         u(slices));
  Buf* rr = uniform({u(M), u(N), 0, hb, 0, 0, u(co), bio, 0, 0, 0, 0, 0, u(slices), 0, 0});
  uint32_t gx, gy;
  grid(M * N, 256, gx, gy);
  launch("mm_reduce", {bind(part), bind(out), bind(bt), bind_buf(rr)}, gx, gy);
}

// out (contiguous, word offset co) = a @ b (+ bias[n]); a, b any 2-D strides. batch > 1: a and b are 3-D (batch
// strides from dim 0) and the whole batch is one dispatch (no split-K then).
static void mm_into(const Tensor& a3, const Tensor& b3, const Tensor* bias, const Tensor& out, int64_t co, int64_t batch = 1) {
  Tensor a = a3.dim() == 3 ? a3.select(0, 0) : a3, b = b3.dim() == 3 ? b3.select(0, 0) : b3;
  uint32_t bsa = batch > 1 ? u(a3.stride(0)) : 0u, bsb = batch > 1 ? u(b3.stride(0)) : 0u;
  int64_t M = a.size(0), K = a.size(1), N = b.size(1);
  // rows go on the dispatch's y dimension (at most 65535 tiles of >= 16 rows): very tall products (a Linear over
  // every pixel of a large batch) run as row blocks, each a contiguous slab of out
  constexpr int64_t kRows = (int64_t)kMaxGroups * 16;
  if (batch == 1 && M > kRows) {
    for (int64_t r0 = 0; r0 < M; r0 += kRows)
      mm_into(a.narrow(0, r0, std::min(kRows, M - r0)), b, bias, out, co + r0 * N, 1);
    return;
  }
  if (mm_coop(a, b, bias, out, co, batch, bsa, bsb)) return;
  const Tensor& bt = bias ? *bias : a;
  int tile = M <= 32 ? 2 : (N <= 32 ? 1 : (M >= 256 && N >= 256 ? 5 : 0));
  // vectorised kernel (tile index -1): every load and store is a 16-byte vec4, so offsets, the non-unit
  // strides and the contiguous dimensions must all be multiples of 4
  auto m4 = [](int64_t v) { return v % 4 == 0; };
  bool akf = a.stride(1) == 1, bnf = b.stride(1) == 1;
  bool vec = M >= 64 && N >= 64 && m4(N) && m4(K) && m4(co) && m4(a.storage_offset()) && m4(b.storage_offset()) &&
             (akf ? m4(a.stride(0)) : (a.stride(0) == 1 && m4(a.stride(1)) && m4(M))) &&
             (bnf ? m4(b.stride(0)) : (b.stride(0) == 1 && m4(b.stride(1)))) &&
             (batch == 1 || (m4(bsa) && m4(bsb)));
  if (vec) tile = -1;
  MmKernel kn = mm_kernel(akf, bnf, tile);
  int64_t tiles = cdiv(M, kn.bm) * cdiv(N, kn.bn);
  int64_t slices = std::max<int64_t>(1, std::min<int64_t>(192 / tiles, K / 128));
  int64_t kslice = cdiv(cdiv(K, slices), 16) * 16;
  slices = cdiv(K, kslice);
  if (batch > 1) { slices = 1; kslice = cdiv(K, 16) * 16; }
  uint32_t hb = bias ? 1 : 0, bio = bias ? u(bias->storage_offset()) : 0u;
  if (slices == 1) {
    Buf* pr = uniform({u(M), u(N), u(K), hb, u(a.storage_offset()), u(b.storage_offset()), u(co), bio,
                       u(a.stride(0)), u(a.stride(1)), u(b.stride(0)), u(b.stride(1)), u(kslice), 1, bsa, bsb});
    launch(kn.name.c_str(), {bind(a), bind(b), bind(out), bind_buf(pr), bind(bt)}, u(cdiv(N, kn.bn)), u(cdiv(M, kn.bm)), u(batch));
    return;
  }
  Tensor part = empty_dev({slices * M * N}, at::kFloat);
  Buf* pr = uniform({u(M), u(N), u(K), hb, u(a.storage_offset()), u(b.storage_offset()), 0, bio,
                     u(a.stride(0)), u(a.stride(1)), u(b.stride(0)), u(b.stride(1)), u(kslice), u(slices), 0, 0});
  launch(kn.name.c_str(), {bind(a), bind(b), bind(part), bind_buf(pr), bind(bt)}, u(cdiv(N, kn.bn)), u(cdiv(M, kn.bm)), u(slices));
  Buf* rr = uniform({u(M), u(N), 0, hb, 0, 0, u(co), bio, 0, 0, 0, 0, 0, u(slices), 0, 0});
  uint32_t gx, gy;
  grid(M * N, 256, gx, gy);
  launch("mm_reduce", {bind(part), bind(out), bind(bt), bind_buf(rr)}, gx, gy);
}

static Tensor mm_(const Tensor& a, const Tensor& b) {
  NEED(f32(a) && f32(b) && a.dim() == 2 && b.dim() == 2, "float32 2-D mm");
  Tensor out = empty_dev({a.size(0), b.size(1)}, at::kFloat);
  if (out.numel() == 0) return out;
  if (a.size(1) == 0) { fill_dev(out, 0.f); return out; }
  mm_into(a, b, nullptr, out, 0);
  return out;
}

static Tensor addmm_(const Tensor& bias, const Tensor& a, const Tensor& b, const Scalar& beta, const Scalar& alpha) {
  NEED(f32(a) && f32(b) && f32(bias) && a.dim() == 2 && b.dim() == 2, "float32 addmm");
  int64_t M = a.size(0), N = b.size(1);
  Tensor out = empty_dev({M, N}, at::kFloat);
  if (out.numel() == 0) return out;
  bool fused = beta.to<double>() == 1 && alpha.to<double>() == 1 && bias.dim() == 1 && bias.size(0) == N &&
               bias.stride(0) == 1 && a.size(1) > 0;
  if (fused) {  // nn.Linear: bias added in the GEMM epilogue
    mm_into(a, b, &bias, out, 0);
    return out;
  }
  if (a.size(1) == 0) fill_dev(out, 0.f);
  else mm_into(a, b, nullptr, out, 0);
  if (alpha.to<double>() != 1) ew_into(ew::MUL, &out, nullptr, out, 1.f, alpha.to<float>());
  if (beta.to<double>() != 0) ew_into(ew::ADD, &out, &bias, out, beta.to<float>());
  return out;
}

static Tensor bmm_(const Tensor& a, const Tensor& b) {
  NEED(f32(a) && f32(b) && a.dim() == 3 && b.dim() == 3, "float32 3-D bmm");
  int64_t B = a.size(0), m = a.size(1), n = b.size(2);
  Tensor out = empty_dev({B, m, n}, at::kFloat);
  if (out.numel() == 0) return out;
  if (a.size(2) == 0) { fill_dev(out, 0.f); return out; }
  for (int64_t i0 = 0; i0 < B; i0 += 65535) {  // the batch is the dispatch's z dimension (at most 65535)
    int64_t nb = std::min<int64_t>(65535, B - i0);
    mm_into(a.narrow(0, i0, nb), b.narrow(0, i0, nb), nullptr, out, i0 * m * n, nb);
  }
  return out;
}

void bind_linalg(py::module_& m) {
  m.def("set_mm_planner", [](py::function f) { OMT_LOCK; g_mm_planner = f; });
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  OMT_IMPL(m, mm, mm_);
  OMT_IMPL(m, addmm, addmm_);
  OMT_IMPL(m, bmm, bmm_);
}

}  // namespace omt
