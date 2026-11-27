// Fused SGD and Adam / AdamW (torch.optim's fused=True path): one pass over each parameter.
#include "omt.h"

namespace omt {

static void ew_launch(const char* k, const std::vector<Binding>& b, int64_t total) {
  uint32_t gx, gy;
  grid(total, 256, gx, gy);
  launch(k, b, gx, gy);
}

// GradScaler's grad_scale / found_inf: single float32 device values, read by the kernels (never by the host)
static bool scaler_arg(const std::optional<Tensor>& t) {
  if (!t || !t->defined()) return false;
  NEED(f32(*t) && t->numel() == 1, "float32 one-element grad_scale / found_inf on the device");
  return true;
}
// an unused read-only slot binds the gradient (already bound read-only), so the shared dummy buffer is never bound
// both read-only and writable in one dispatch (which would force a copy)
static Binding opt_bind(const std::optional<Tensor>& t, bool on, const Tensor& grad) { return on ? bind(*t) : bind(grad); }
static uint32_t opt_off(const std::optional<Tensor>& t, bool on) { return on ? u(t->storage_offset()) : 0u; }

static void fused_sgd_(at::TensorList params, at::TensorList grads, at::TensorList momentum_bufs, double weight_decay,
                       double momentum, double lr, double dampening, bool nesterov, bool maximize, bool is_first_step,
                       const std::optional<Tensor>& grad_scale, const std::optional<Tensor>& found_inf) {
  bool gs = scaler_arg(grad_scale), fi = scaler_arg(found_inf);
  for (size_t i = 0; i < params.size(); i++)
    NEED(f32(params[i]) && f32(grads[i]) && params[i].is_contiguous() && grads[i].is_contiguous(), "contiguous float32 params");
  Buf* h = uniform({fbits((float)lr), fbits((float)momentum), fbits((float)dampening), fbits((float)weight_decay),
                    nesterov ? 1u : 0u, is_first_step ? 1u : 0u, maximize ? 1u : 0u, (gs ? 1u : 0u) | (fi ? 2u : 0u)});
  for (size_t i = 0; i < params.size(); i++) {
    bool has_m = momentum != 0 && momentum_bufs.size() > i && momentum_bufs[i].defined();
    Binding mb = has_m ? bind(momentum_bufs[i]) : bind_buf(dummy_buf());
    Buf* a = uniform({u(params[i].numel()), u(params[i].storage_offset()), u(grads[i].storage_offset()),
                      has_m ? u(momentum_bufs[i].storage_offset()) : 0u, opt_off(grad_scale, gs), opt_off(found_inf, fi), 0, 0});
    ew_launch("sgd", {bind(params[i]), bind(grads[i]), mb, opt_bind(grad_scale, gs, grads[i]), opt_bind(found_inf, fi, grads[i]), bind_buf(a),
                      bind_buf(h)}, params[i].numel());
  }
}

static void adam_impl(at::TensorList params, at::TensorList grads, at::TensorList exp_avgs, at::TensorList exp_avg_sqs,
                      at::TensorList max_exp_avg_sqs, at::TensorList state_steps, double lr, double beta1, double beta2,
                      double weight_decay, double eps, bool amsgrad, bool maximize, bool decoupled,
                      const std::optional<Tensor>& grad_scale, const std::optional<Tensor>& found_inf) {
  bool gs = scaler_arg(grad_scale), fi = scaler_arg(found_inf);
  for (size_t i = 0; i < params.size(); i++) {
    NEED(f32(params[i]) && f32(grads[i]) && f32(exp_avgs[i]) && f32(exp_avg_sqs[i]) && f32(state_steps[i]),
         "float32 params and device step tensors");
    NEED(params[i].is_contiguous() && grads[i].is_contiguous() && exp_avgs[i].is_contiguous() && exp_avg_sqs[i].is_contiguous(),
         "contiguous params");
    if (amsgrad) NEED(max_exp_avg_sqs.size() > i && f32(max_exp_avg_sqs[i]) && max_exp_avg_sqs[i].is_contiguous(), "AMSGrad state");
  }
  Buf* h = uniform({fbits((float)lr), fbits((float)beta1), fbits((float)beta2), fbits((float)eps), fbits((float)weight_decay),
                    decoupled ? 1u : 0u, maximize ? 1u : 0u, (gs ? 1u : 0u) | (fi ? 2u : 0u) | (amsgrad ? 4u : 0u)});
  for (size_t i = 0; i < params.size(); i++) {
    Binding vm = amsgrad ? bind(max_exp_avg_sqs[i]) : bind_buf(dummy_buf());
    Buf* a = uniform({u(params[i].numel()), u(params[i].storage_offset()), u(grads[i].storage_offset()),
                      u(exp_avgs[i].storage_offset()), u(exp_avg_sqs[i].storage_offset()), u(state_steps[i].storage_offset()),
                      amsgrad ? u(max_exp_avg_sqs[i].storage_offset()) : 0u, opt_off(grad_scale, gs), opt_off(found_inf, fi), 0, 0, 0});
    ew_launch("adam", {bind(params[i]), bind(grads[i]), bind(exp_avgs[i]), bind(exp_avg_sqs[i]), bind(state_steps[i]), vm,
                       opt_bind(grad_scale, gs, grads[i]), opt_bind(found_inf, fi, grads[i]), bind_buf(a), bind_buf(h)}, params[i].numel());
  }
}
static void fused_adam_(at::TensorList params, at::TensorList grads, at::TensorList exp_avgs, at::TensorList exp_avg_sqs,
                        at::TensorList max_exp_avg_sqs, at::TensorList state_steps, double lr, double beta1, double beta2,
                        double weight_decay, double eps, bool amsgrad, bool maximize,
                        const std::optional<Tensor>& grad_scale, const std::optional<Tensor>& found_inf) {
  adam_impl(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, beta1, beta2, weight_decay, eps, amsgrad,
            maximize, false, grad_scale, found_inf);
}
static void fused_adamw_(at::TensorList params, at::TensorList grads, at::TensorList exp_avgs, at::TensorList exp_avg_sqs,
                         at::TensorList max_exp_avg_sqs, at::TensorList state_steps, double lr, double beta1, double beta2,
                         double weight_decay, double eps, bool amsgrad, bool maximize,
                         const std::optional<Tensor>& grad_scale, const std::optional<Tensor>& found_inf) {
  adam_impl(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, beta1, beta2, weight_decay, eps, amsgrad,
            maximize, true, grad_scale, found_inf);
}

// ---- GradScaler (kernels/amp.wgsl) ----
static void amp_unscale_(at::TensorList grads, Tensor& found_inf, const Tensor& inv_scale) {
  NEED(f32(found_inf) && found_inf.numel() == 1 && f32(inv_scale) && inv_scale.numel() == 1, "float32 found_inf / inv_scale");
  for (auto& g : grads) NEED(f32(g) && g.is_contiguous(), "contiguous float32 gradients");
  for (auto& g : grads) {
    if (!g.numel()) continue;
    Buf* ub = uniform({u(g.numel()), u(g.storage_offset()), u(inv_scale.storage_offset()), u(found_inf.storage_offset()),
                       0, 0, 0, 0, 0, 0, 0, 0});
    ew_launch("amp", {bind(g), bind(inv_scale), bind(found_inf), bind_buf(dummy_buf()), bind_buf(ub)}, g.numel());
  }
}
static Tensor& amp_update_scale_(Tensor& scale, Tensor& tracker, const Tensor& found_inf, double growth, double backoff,
                                 int64_t interval) {
  NEED(f32(scale) && scale.numel() == 1 && is_dev(tracker) && tracker.scalar_type() == at::kInt && tracker.numel() == 1 &&
       f32(found_inf) && found_inf.numel() == 1, "GradScaler state on the device");
  Buf* ub = uniform({1, 0, 0, u(found_inf.storage_offset()), 1, u(scale.storage_offset()), u(tracker.storage_offset()),
                     u(interval), fbits((float)growth), fbits((float)backoff), 0, 0});
  launch("amp", {bind(scale), bind_buf(dummy_buf()), bind(found_inf), bind(tracker), bind_buf(ub)}, 1);
  return scale;
}

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  OMT_IMPL(m, _fused_sgd_, fused_sgd_);
  OMT_IMPL(m, _fused_adam_, fused_adam_);
  OMT_IMPL(m, _fused_adamw_, fused_adamw_);
  OMT_IMPL(m, _amp_foreach_non_finite_check_and_unscale_, amp_unscale_);
  OMT_IMPL(m, _amp_update_scale_, amp_update_scale_);
}

}  // namespace omt
