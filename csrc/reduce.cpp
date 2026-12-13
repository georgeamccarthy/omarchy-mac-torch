// Reductions (sum, mean, argmax/argmin), softmax / log_softmax over any dim, nll_loss.
#include "omt.h"

#include <ATen/native/Resize.h>

namespace omt {

// view x (contiguous) as (outer, red, inner) around the reduced dims; non-adjacent reduced dims are moved last first
struct Split {
  Tensor x;
  int64_t outer = 1, red = 1, inner = 1;
  std::vector<int64_t> out_shape;
};
static Split split_dims(const Tensor& x_, IntArrayRef dims_in, bool keepdim) {
  int64_t nd = x_.dim();
  std::vector<int64_t> dims;
  if (dims_in.empty()) for (int64_t i = 0; i < nd; i++) dims.push_back(i);
  else for (auto d : dims_in) dims.push_back(c10::maybe_wrap_dim(d, std::max<int64_t>(nd, 1)));
  std::sort(dims.begin(), dims.end());
  dims.erase(std::unique(dims.begin(), dims.end()), dims.end());
  Split s;
  for (int64_t i = 0; i < nd; i++) {
    bool r = std::find(dims.begin(), dims.end(), i) != dims.end();
    if (r) { if (keepdim) s.out_shape.push_back(1); }
    else s.out_shape.push_back(x_.size(i));
  }
  bool adjacent = true;
  for (size_t i = 1; i < dims.size(); i++) adjacent = adjacent && dims[i] == dims[i - 1] + 1;
  if (nd == 0) { s.x = x_; return s; }
  if (adjacent) {
    s.x = contig(x_);
    for (int64_t i = 0; i < dims.front(); i++) s.outer *= x_.size(i);
    for (int64_t i = dims.front(); i <= dims.back(); i++) s.red *= x_.size(i);
    for (int64_t i = dims.back() + 1; i < nd; i++) s.inner *= x_.size(i);
  } else {
    std::vector<int64_t> perm;
    for (int64_t i = 0; i < nd; i++) if (std::find(dims.begin(), dims.end(), i) == dims.end()) { perm.push_back(i); s.outer *= x_.size(i); }
    for (auto d : dims) { perm.push_back(d); s.red *= x_.size(d); }
    s.x = contig(x_.permute(perm));
  }
  return s;
}

// mode: 0 sum (times scale), 1 max, 2 min
static void launch_reduce(const Tensor& x, int64_t outer, int64_t red, int64_t inner, const Tensor& out, float scale,
                          uint32_t mode = 0) {
  int64_t outs = outer * inner;
  if (outs < 128 && red >= 16384) {  // too few outputs to fill the GPU: split each reduction over K workgroups
    int64_t K = std::min<int64_t>(256, cdiv(red, 4096)), chunk = cdiv(red, K);
    Tensor part = empty_dev({outs * K}, at::kFloat);
    uint32_t gx, gy;
    grid(outs * K, 1, gx, gy);
    launch("reduce_part", {bind(x), bind(part), bind_buf(uniform({u(outer), u(red), u(inner), u(x.storage_offset()), u(chunk), u(K), mode, 0}))}, gx, gy);
    launch_reduce(part, outs, K, 1, out, scale, mode);
    return;
  }
  Buf* ub = uniform({u(outer), u(red), u(inner), u(x.storage_offset()), u(out.storage_offset()), fbits(scale), mode, 0});
  uint32_t gx, gy;
  if (inner >= 16 && red >= 64 && outer <= kMaxGroups && cdiv(inner, 16) <= kMaxGroups) {  // wide columns: coalesced column reduction
    launch("reduce_cols", {bind(x), bind(out), bind_buf(ub)}, u(cdiv(inner, 16)), u(outer));
    return;
  }
  if (red >= 64 || outs < 4096) {  // one workgroup per output, tree reduction
    grid(outs, 1, gx, gy);
    launch("reduce_wg", {bind(x), bind(out), bind_buf(ub)}, gx, gy);
  } else {  // many short reductions: one thread each
    grid(outs, 64, gx, gy);
    launch("reduce", {bind(x), bind(out), bind_buf(ub)}, gx, gy);
  }
}

static Tensor reduce_dims(const Tensor& x, IntArrayRef dims, bool keepdim, bool mean, std::optional<at::ScalarType> dt,
                          uint32_t mode = 0) {
  NEED(f32(x) && (!dt || *dt == at::kFloat), "float32 reductions");
  Split s = split_dims(x, dims, keepdim);
  Tensor out = empty_dev(s.out_shape, at::kFloat);
  if (out.numel() == 0) return out;
  NEED(s.red > 0 || mode == 0, "max/min of an empty dimension");  // PyTorch raises; let the CPU say so
  if (s.red == 0) { fill_dev(out, mean ? NAN : 0.f); return out; }
  launch_reduce(s.x, s.outer, s.red, s.inner, out, mean ? 1.f / (float)s.red : 1.f, mode);
  return out;
}

// ---- amax / amin, and vector norms (clip_grad_norm_) built from the reductions ----
static Tensor amax_(const Tensor& x, IntArrayRef dim, bool keepdim) { return reduce_dims(x, dim, keepdim, false, std::nullopt, 1); }
static Tensor amin_(const Tensor& x, IntArrayRef dim, bool keepdim) { return reduce_dims(x, dim, keepdim, false, std::nullopt, 2); }

static Tensor vector_norm_(const Tensor& x, const Scalar& ord_, at::OptionalIntArrayRef dim, bool keepdim,
                           std::optional<at::ScalarType> dt) {
  NEED(f32(x) && (!dt || *dt == at::kFloat), "float32 vector norm");
  double ord = ord_.toDouble();
  IntArrayRef d = dim.value_or(IntArrayRef{});
  if (x.numel() == 0 && std::isinf(ord)) NEED(false, "inf-norm of an empty tensor");  // PyTorch raises (or returns 0)
  Tensor a = ew_new(ew::ABS, &x, nullptr);
  if (std::isinf(ord)) return reduce_dims(a, d, keepdim, false, std::nullopt, ord > 0 ? 1 : 2);
  if (ord == 1) return reduce_dims(a, d, keepdim, false, std::nullopt);
  if (ord == 2) {
    Tensor sq = ew_new(ew::SQUARE, &x, nullptr);
    Tensor s = reduce_dims(sq, d, keepdim, false, std::nullopt);
    ew_into(ew::SQRT, &s, nullptr, s);
    return s;
  }
  NEED(ord > 0, "vector norm with ord <= 0");  // ord 0 counts non-zeros; negative orders need special zero handling
  Tensor p = ew_new(ew::POW, &a, nullptr, (float)ord);
  Tensor s = reduce_dims(p, d, keepdim, false, std::nullopt);
  ew_into(ew::POW, &s, nullptr, s, (float)(1.0 / ord));
  return s;
}
static Tensor& vector_norm_out_(const Tensor& x, const Scalar& ord, at::OptionalIntArrayRef dim, bool keepdim,
                                std::optional<at::ScalarType> dt, Tensor& out) {
  NEED(f32(out), "float32 out");
  Tensor r = vector_norm_(x, ord, dim, keepdim, dt);
  at::native::resize_output(out, r.sizes());
  copy_dev(r, out);
  return out;
}

Tensor sum_rows(const Tensor& x2d) {  // (R, D) -> (D): column sums, parallel over rows (split reduction)
  return reduce_dims(x2d, IntArrayRef{0}, false, false, std::nullopt);
}
static Tensor sum_default(const Tensor& x, std::optional<at::ScalarType> dt) {
  auto st = x.scalar_type();
  if (st == at::kBool || st == at::kByte || st == at::kLong || st == at::kInt) {  // counts: int64 result
    NEED(!dt || *dt == at::kLong, "sum dtype");
    Tensor xc = contig(x);
    Tensor out = empty_dev({}, at::kLong);
    int kind = st == at::kInt ? 1 : (st == at::kLong ? 2 : 3);
    launch("isum", {bind(xc), bind(out), bind_buf(uniform({u(xc.numel()), u(xc.storage_offset()), u(kind), 0}))}, 1);
    return out;
  }
  return reduce_dims(x, {}, false, false, dt);
}
static Tensor sum_dim(const Tensor& x, at::OptionalIntArrayRef dim, bool keepdim, std::optional<at::ScalarType> dt) {
  return reduce_dims(x, dim.value_or(IntArrayRef{}), keepdim, false, dt);
}
static Tensor mean_dim(const Tensor& x, at::OptionalIntArrayRef dim, bool keepdim, std::optional<at::ScalarType> dt) {
  return reduce_dims(x, dim.value_or(IntArrayRef{}), keepdim, true, dt);
}
static Tensor mean_default(const Tensor& x, std::optional<at::ScalarType> dt) { return reduce_dims(x, {}, false, true, dt); }

static Tensor arg_impl(const Tensor& x_, std::optional<int64_t> dim, bool keepdim, uint32_t mode) {
  NEED(f32(x_) && x_.numel() > 0, "float32 argmax");
  Split s;
  if (!dim) {
    s.x = contig(x_);
    s.red = x_.numel();
    if (keepdim) s.out_shape.assign(x_.dim(), 1);
  } else {
    int64_t d = c10::maybe_wrap_dim(*dim, std::max<int64_t>(x_.dim(), 1));
    s = split_dims(x_, x_.dim() ? IntArrayRef{d} : IntArrayRef{}, keepdim);
  }
  Tensor out = empty_dev(s.out_shape, at::kLong);
  uint32_t gx, gy;
  grid(s.outer * s.inner, 1, gx, gy);
  launch("argmax_row", {bind(s.x), bind(out), bind_buf(uniform({u(s.outer), u(s.red), u(s.inner), u(s.x.storage_offset()), mode, 0, 0, 0}))}, gx, gy);
  return out;
}
static Tensor argmax_(const Tensor& x, std::optional<int64_t> dim, bool keepdim) { return arg_impl(x, dim, keepdim, 0); }
static Tensor argmin_(const Tensor& x, std::optional<int64_t> dim, bool keepdim) { return arg_impl(x, dim, keepdim, 1); }

// ---- max / min: full reductions, and along a dim with indices (argmax/argmin: first index, NaN wins) ----
static Tensor max_full(const Tensor& x) { NEED(x.numel() > 0, "max of an empty tensor"); return reduce_dims(x, {}, false, false, std::nullopt, 1); }
static Tensor min_full(const Tensor& x) { NEED(x.numel() > 0, "min of an empty tensor"); return reduce_dims(x, {}, false, false, std::nullopt, 2); }
static std::tuple<Tensor, Tensor> max_dim_(const Tensor& x, int64_t dim, bool keepdim) {
  NEED(f32(x) && x.numel() > 0, "float32 max along a dim");
  int64_t d = c10::maybe_wrap_dim(dim, std::max<int64_t>(x.dim(), 1));
  return {reduce_dims(x, x.dim() ? IntArrayRef{d} : IntArrayRef{}, keepdim, false, std::nullopt, 1), arg_impl(x, dim, keepdim, 0)};
}
static std::tuple<Tensor, Tensor> min_dim_(const Tensor& x, int64_t dim, bool keepdim) {
  NEED(f32(x) && x.numel() > 0, "float32 min along a dim");
  int64_t d = c10::maybe_wrap_dim(dim, std::max<int64_t>(x.dim(), 1));
  return {reduce_dims(x, x.dim() ? IntArrayRef{d} : IntArrayRef{}, keepdim, false, std::nullopt, 2), arg_impl(x, dim, keepdim, 1)};
}

// ---- topk (radix select + bitonic sort, one workgroup per row; see kernels/topk.wgsl) ----
static std::tuple<Tensor, Tensor> topk_(const Tensor& x_, int64_t k, int64_t dim, bool largest, bool sorted) {
  NEED(f32(x_), "float32 topk");
  Tensor x0 = x_.dim() == 0 ? x_.unsqueeze(0) : x_;
  int64_t d = c10::maybe_wrap_dim(dim, x0.dim());
  int64_t N = x0.size(d);
  TORCH_CHECK(k >= 0 && k <= N, "selected index k out of range");
  NEED(k <= 1024, "topk with k > 1024");
  Tensor xt = contig(x0.movedim(d, -1));
  std::vector<int64_t> oshape = xt.sizes().vec();
  oshape.back() = k;
  Tensor vals = empty_dev(oshape, at::kFloat), inds = empty_dev(oshape, at::kLong);
  int64_t R = N ? xt.numel() / N : 0;
  if (k > 0 && R > 0) {
    int64_t kp = 1;
    while (kp < k) kp *= 2;
    kp = std::max<int64_t>(kp, 2);
    uint32_t gx, gy;
    grid(R, 1, gx, gy);
    launch("topk", {bind(xt), bind(vals), bind(inds),
                    bind_buf(uniform({u(R), u(N), u(k), u(kp), u(xt.storage_offset()), largest ? 1u : 0u, 0, 0}))}, gx, gy);
  }
  (void)sorted;  // results always come out sorted, which unsorted callers also accept
  if (x_.dim() == 0) return {vals.squeeze(0), inds.squeeze(0)};
  return {contig(vals.movedim(-1, d)), contig(inds.movedim(-1, d))};
}
static std::tuple<Tensor&, Tensor&> topk_out_(const Tensor& x, int64_t k, int64_t dim, bool largest, bool sorted, Tensor& v,
                                              Tensor& i) {
  NEED(f32(v) && is_dev(i) && i.scalar_type() == at::kLong, "topk out dtypes");
  auto [rv, ri] = topk_(x, k, dim, largest, sorted);
  at::native::resize_output(v, rv.sizes());
  at::native::resize_output(i, ri.sizes());
  copy_dev(rv, v);
  copy_dev(ri, i);
  return {v, i};
}

// ---- softmax ----

static void dims3(const Tensor& x, int64_t dim, int64_t& outer, int64_t& d, int64_t& inner) {
  int64_t nd = std::max<int64_t>(x.dim(), 1);
  dim = c10::maybe_wrap_dim(dim, nd);
  outer = 1; inner = 1; d = x.dim() ? x.size(dim) : 1;
  for (int64_t i = 0; i < dim; i++) outer *= x.size(i);
  for (int64_t i = dim + 1; i < x.dim(); i++) inner *= x.size(i);
}
static Tensor softmax_impl(const Tensor& x_, int64_t dim, bool half, uint32_t mode) {
  NEED(f32(x_) && !half, "float32 softmax");
  Tensor x = contig(x_);
  int64_t outer, d, inner;
  dims3(x, dim, outer, d, inner);
  Tensor out = empty_dev(x.sizes(), at::kFloat);
  if (!x.numel()) return out;
  uint32_t gx, gy;
  if (inner == 1 && d <= 256) {  // short last-dim rows (attention scores): 8 rows per workgroup
    grid(cdiv(outer, 8), 1, gx, gy);
    launch("softmax_rows", {bind(x), bind(out), bind_buf(uniform({u(outer), u(d), mode, u(x.storage_offset()), 0, 0, 0, 0}))}, gx, gy);
    return out;
  }
  grid(outer * inner, 1, gx, gy);
  launch("softmax", {bind(x), bind(out), bind_buf(uniform({u(outer), u(d), u(inner), mode, u(x.storage_offset()), 0, 0, 0}))}, gx, gy);
  return out;
}
static Tensor softmax_(const Tensor& x, int64_t dim, bool half) { return softmax_impl(x, dim, half, 0); }
static Tensor log_softmax_(const Tensor& x, int64_t dim, bool half) { return softmax_impl(x, dim, half, 1); }
static Tensor smax_bwd_impl(const Tensor& g_, const Tensor& y_, int64_t dim, at::ScalarType dt, uint32_t mode) {
  NEED(f32(g_) && f32(y_) && dt == at::kFloat, "float32 softmax backward");
  Tensor g = base0(g_), y = base0(y_);
  int64_t outer, d, inner;
  dims3(y, dim, outer, d, inner);
  Tensor out = empty_dev(y.sizes(), at::kFloat);
  if (!y.numel()) return out;
  uint32_t gx, gy;
  if (inner == 1 && d <= 256) {
    grid(cdiv(outer, 8), 1, gx, gy);
    launch("softmax_rows_bwd", {bind(g), bind(y), bind(out), bind_buf(uniform({u(outer), u(d), mode, 0, 0, 0, 0, 0}))}, gx, gy);
    return out;
  }
  grid(outer * inner, 1, gx, gy);
  launch("softmax_bwd", {bind(g), bind(y), bind(out), bind_buf(uniform({u(outer), u(d), u(inner), mode, 0, 0, 0, 0}))}, gx, gy);
  return out;
}
static Tensor softmax_bwd_(const Tensor& g, const Tensor& y, int64_t dim, at::ScalarType dt) { return smax_bwd_impl(g, y, dim, dt, 0); }
static Tensor log_softmax_bwd_(const Tensor& g, const Tensor& y, int64_t dim, at::ScalarType dt) { return smax_bwd_impl(g, y, dim, dt, 1); }

// ---- nll_loss: F.cross_entropy decomposes into log_softmax + nll_loss, both on the GPU ----

static std::tuple<Tensor, Tensor> nll_fwd(const Tensor& x_, const Tensor& t_, const std::optional<Tensor>& w_,
                                          int64_t reduction, int64_t ignore) {
  NEED(f32(x_) && x_.dim() == 2 && is_dev(t_) && t_.scalar_type() == at::kLong, "nll_loss on (N, C) float32");
  bool hw = w_ && w_->defined();
  NEED(!hw || f32(*w_), "float32 weight");
  Tensor x = contig(x_), t = contig(t_);
  Tensor w = hw ? contig(*w_) : x;
  int64_t n = x.size(0), c = x.size(1);
  Tensor loss = empty_dev({n}, at::kFloat), wr = empty_dev({n}, at::kFloat);
  uint32_t gx, gy;
  grid(n, 256, gx, gy);
  launch("nll_fwd", {bind(x), bind(t), bind(w), bind(loss), bind(wr),
                     bind_buf(uniform({u(n), u(c), (uint32_t)(int32_t)ignore, hw ? 1u : 0u, u(x.storage_offset()),
                                       u(t.storage_offset()), hw ? u(w.storage_offset()) : 0u, 0}))}, gx, gy);
  if (reduction == 0) {  // none
    Tensor tw = empty_dev({}, at::kFloat);
    fill_dev(tw, 0.f);
    return {loss, tw};
  }
  Tensor ls = reduce_dims(loss, {}, false, false, std::nullopt), tw = reduce_dims(wr, {}, false, false, std::nullopt);
  if (reduction == 2) return {ls, tw};
  return {ew_new(ew::DIV, &ls, &tw), tw};
}

static Tensor nll_bwd(const Tensor& g_, const Tensor& x, const Tensor& t_, const std::optional<Tensor>& w_,
                      int64_t reduction, int64_t ignore, const Tensor& total_weight) {
  NEED(f32(x) && x.dim() == 2 && f32(g_) && is_dev(t_) && t_.scalar_type() == at::kLong, "nll_loss backward on (N, C)");
  bool hw = w_ && w_->defined();
  NEED(!hw || f32(*w_), "float32 weight");
  Tensor g = contig(g_), t = contig(t_);
  Tensor w = hw ? contig(*w_) : x;
  int64_t n = x.size(0), c = x.size(1);
  Tensor scale;
  if (reduction == 1) scale = ew_new(ew::RECIP, &total_weight, nullptr);
  else { scale = empty_dev({}, at::kFloat); fill_dev(scale, 1.f); }
  Tensor gx = empty_dev(x.sizes(), at::kFloat);
  uint32_t gxx, gy;
  grid(n * c, 256, gxx, gy);
  launch("nll_bwd", {bind(g), bind(t), bind(w), bind(scale), bind(gx),
                     bind_buf(uniform({u(n), u(c), (uint32_t)(int32_t)ignore, hw ? 1u : 0u, u(t.storage_offset()),
                                       hw ? u(w.storage_offset()) : 0u, reduction == 0 ? 1u : 0u, u(g.storage_offset())}))},
         gxx, gy);
  return gx;
}


// ---- all / any (bool results) ----
static Tensor bool_reduce(const Tensor& x_, at::OptionalIntArrayRef dims, bool keepdim, uint32_t mode) {
  int kind = x_.scalar_type() == at::kFloat ? 0 : x_.scalar_type() == at::kInt ? 1 : x_.scalar_type() == at::kLong ? 2
           : (x_.scalar_type() == at::kBool || x_.scalar_type() == at::kByte) ? 3 : -1;
  NEED(is_dev(x_) && kind >= 0, "all/any dtype");
  IntArrayRef d = dims.value_or(IntArrayRef{});
  // split_dims permutes with a float copy; for other dtypes only adjacent dims (or all) are supported
  Split s;
  if (d.empty()) { s.x = contig(x_); s.red = x_.numel(); if (keepdim) s.out_shape.assign(x_.dim(), 1); }
  else s = split_dims(x_, d, keepdim);
  Tensor out = empty_dev(s.out_shape, at::kBool);
  int64_t outs = s.outer * s.inner;
  if (!outs) return out;
  Buf* ub = uniform({u(s.outer), u(s.red), u(s.inner), u(s.x.storage_offset()), u(kind), mode, 0, 0});
  uint32_t gx, gy;
  grid(cdiv(outs, 4), 256, gx, gy);
  launch("breduce", {bind(s.x), bind(out), bind_buf(ub)}, gx, gy);
  return out;
}
static Tensor all_full(const Tensor& x) { return bool_reduce(x, std::nullopt, false, 0); }
static Tensor any_full(const Tensor& x) { return bool_reduce(x, std::nullopt, false, 1); }
static Tensor all_dim(const Tensor& x, int64_t d, bool k) { return bool_reduce(x, IntArrayRef{d}, k, 0); }
static Tensor any_dim(const Tensor& x, int64_t d, bool k) { return bool_reduce(x, IntArrayRef{d}, k, 1); }
static Tensor all_dims(const Tensor& x, at::OptionalIntArrayRef d, bool k) { return bool_reduce(x, d, k, 0); }
static Tensor any_dims(const Tensor& x, at::OptionalIntArrayRef d, bool k) { return bool_reduce(x, d, k, 1); }
static Tensor& bool_out(const Tensor& r, Tensor& out) {
  NEED(is_dev(out) && out.scalar_type() == at::kBool, "bool out");
  at::native::resize_output(out, r.sizes());
  copy_dev(r, out);
  return out;
}
static Tensor& all_out(const Tensor& x, int64_t d, bool k, Tensor& o) { return bool_out(all_dim(x, d, k), o); }
static Tensor& any_out(const Tensor& x, int64_t d, bool k, Tensor& o) { return bool_out(any_dim(x, d, k), o); }
static Tensor& all_dims_out(const Tensor& x, at::OptionalIntArrayRef d, bool k, Tensor& o) { return bool_out(all_dims(x, d, k), o); }
static Tensor& any_dims_out(const Tensor& x, at::OptionalIntArrayRef d, bool k, Tensor& o) { return bool_out(any_dims(x, d, k), o); }
static Tensor& all_all_out(const Tensor& x, Tensor& o) { return bool_out(all_full(x), o); }
static Tensor& any_all_out(const Tensor& x, Tensor& o) { return bool_out(any_full(x), o); }

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  OMT_IMPL(m, sum, sum_default);
  OMT_IMPL(m, sum_dim_IntList, sum_dim);
  OMT_IMPL(m, mean_dim, mean_dim);
  OMT_IMPL(m, mean, mean_default);
  OMT_IMPL(m, argmax, argmax_);
  OMT_IMPL(m, amax, amax_);
  OMT_IMPL(m, topk, topk_);
  OMT_IMPL(m, max, max_full);
  OMT_IMPL(m, min, min_full);
  OMT_IMPL(m, max_dim, max_dim_);
  OMT_IMPL(m, min_dim, min_dim_);
  OMT_IMPL(m, topk_values, topk_out_);
  OMT_IMPL(m, amin, amin_);
  OMT_IMPL(m, linalg_vector_norm, vector_norm_);
  OMT_IMPL(m, linalg_vector_norm_out, vector_norm_out_);
  OMT_IMPL(m, argmin, argmin_);
  OMT_IMPL(m, _softmax, softmax_);
  OMT_IMPL(m, _log_softmax, log_softmax_);
  OMT_IMPL(m, _softmax_backward_data, softmax_bwd_);
  OMT_IMPL(m, _log_softmax_backward_data, log_softmax_bwd_);
  OMT_IMPL(m, nll_loss_forward, nll_fwd);
  OMT_IMPL(m, nll_loss_backward, nll_bwd);
  OMT_IMPL(m, all, all_full);
  OMT_IMPL(m, any, any_full);
  OMT_IMPL(m, all_dim, all_dim);
  OMT_IMPL(m, any_dim, any_dim);
  OMT_IMPL(m, all_dims, all_dims);
  OMT_IMPL(m, any_dims, any_dims);
  OMT_IMPL(m, all_out, all_out);
  OMT_IMPL(m, any_out, any_out);
  OMT_IMPL(m, all_dims_out, all_dims_out);
  OMT_IMPL(m, any_dims_out, any_dims_out);
  OMT_IMPL(m, all_all_out, all_all_out);
  OMT_IMPL(m, any_all_out, any_all_out);
}

}  // namespace omt
