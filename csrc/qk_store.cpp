#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/optional.h>

#include "mlx/backend/metal/device.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace mx = mlx::core;
namespace nb = nanobind;
using namespace nb::literals;

namespace {
std::string binary_dir() {
  static std::string dir = [] {
    Dl_info info;
    if (!dladdr(reinterpret_cast<void*>(&binary_dir), &info)) {
      throw std::runtime_error("unable to locate megaqwen_ext");
    }
    return std::filesystem::path(info.dli_fname).parent_path().string();
  }();
  return dir;
}

class QKStore : public mx::Primitive {
 public:
  QKStore(mx::Stream s, uint32_t offset)
      : mx::Primitive(s), offset_(offset) {}

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override {
    const auto& qkv = inputs[0];
    return {
        mx::Shape{qkv.shape(0), qkv.shape(2), qkv.shape(3)},
        inputs[5].shape(),
        inputs[6].shape(),
    };
  }

  void eval_cpu(const std::vector<mx::array>&,
                std::vector<mx::array>&) override {
    throw std::runtime_error("qk_store is GPU only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    auto& qkv = inputs[0];
    auto& wq = inputs[1];
    auto& wk = inputs[2];
    auto& cos = inputs[3];
    auto& sin = inputs[4];
    auto& cache_k = inputs[5];
    auto& cache_v = inputs[6];

    uint32_t M = qkv.shape(0);
    uint32_t H = qkv.shape(2);
    uint32_t D = qkv.shape(3);

    outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
    outputs[1].copy_shared_buffer(cache_k);
    outputs[2].copy_shared_buffer(cache_v);

    auto& device = mx::metal::device(stream().device);
    auto library = device.get_library("megaqwen_ext", binary_dir());
    auto kernel = device.get_kernel("qk_store", library);
    auto& encoder = mx::metal::get_command_encoder(stream());
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_output_array(outputs[0], 0);
    encoder.set_output_array(outputs[1], 1);
    encoder.set_output_array(outputs[2], 2);
    encoder.set_input_array(qkv, 3);
    encoder.set_input_array(wq, 4);
    encoder.set_input_array(wk, 5);
    encoder.set_input_array(cos, 6);
    encoder.set_input_array(sin, 7);
    encoder.set_bytes(offset_, 8);
    encoder.set_bytes(M, 9);
    encoder.set_bytes(H, 10);
    encoder.set_bytes(D, 11);
    encoder.dispatch_threads(MTL::Size(M * H * 32, 1, 1), MTL::Size(256, 1, 1));
  }

  const char* name() const override { return "QKStore"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    return offset_ == static_cast<const QKStore&>(other).offset_;
  }

 private:
  uint32_t offset_;
};

std::vector<mx::array> qk_store(
    const mx::array& qkv, const mx::array& wq, const mx::array& wk,
    const mx::array& cos, const mx::array& sin,
    const mx::array& cache_k, const mx::array& cache_v,
    uint32_t offset, mx::StreamOrDevice s = {}) {
  auto stream = mx::to_stream(s);
  return mx::array::make_arrays(
      {mx::Shape{qkv.shape(0), qkv.shape(2), qkv.shape(3)},
       cache_k.shape(), cache_v.shape()},
      {qkv.dtype(), cache_k.dtype(), cache_v.dtype()},
      std::make_shared<QKStore>(stream, offset),
      {qkv, wq, wk, cos, sin, cache_k, cache_v});
}
} // namespace


class QKBlockStore : public mx::Primitive {
 public:
  QKBlockStore(mx::Stream s, uint32_t offset)
      : mx::Primitive(s), offset_(offset) {}

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override {
    const auto& qkv = inputs[0];
    return {
        mx::Shape{qkv.shape(0), qkv.shape(2), qkv.shape(3)},
        mx::Shape{qkv.shape(0), qkv.shape(2)},
        inputs[5].shape(), inputs[6].shape(), inputs[7].shape(),
    };
  }

  void eval_cpu(const std::vector<mx::array>&,
                std::vector<mx::array>&) override {
    throw std::runtime_error("qk_block_store is GPU only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    auto& qkv = inputs[0];
    uint32_t M = qkv.shape(0), H = qkv.shape(2), D = qkv.shape(3);
    auto& ck = inputs[5];
    auto& cks = inputs[6];
    uint32_t total = ck.shape(0);
    uint32_t blocks = cks.shape(0);

    outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
    outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
    outputs[2].copy_shared_buffer(ck);
    outputs[3].copy_shared_buffer(cks);
    outputs[4].copy_shared_buffer(inputs[7]);

    auto& device = mx::metal::device(stream().device);
    auto library = device.get_library("megaqwen_ext", binary_dir());
    auto& encoder = mx::metal::get_command_encoder(stream());

    auto qk = device.get_kernel("qk_q_store", library);
    encoder.set_compute_pipeline_state(qk);
    encoder.set_output_array(outputs[0], 0);
    encoder.set_output_array(outputs[1], 1);
    encoder.set_output_array(outputs[4], 2);
    encoder.set_input_array(inputs[0], 3);
    encoder.set_input_array(inputs[1], 4);
    encoder.set_input_array(inputs[3], 5);
    encoder.set_input_array(inputs[4], 6);
    encoder.set_bytes(offset_, 7);
    encoder.set_bytes(M, 8);
    encoder.set_bytes(H, 9);
    encoder.set_bytes(D, 10);
    encoder.dispatch_threads(MTL::Size(M * H * 32, 1, 1), MTL::Size(256, 1, 1));

    auto kb = device.get_kernel("qk_k_block_store", library);
    encoder.set_compute_pipeline_state(kb);
    encoder.set_output_array(outputs[2], 0);
    encoder.set_output_array(outputs[3], 1);
    encoder.set_input_array(inputs[0], 2);
    encoder.set_input_array(inputs[2], 3);
    encoder.set_input_array(inputs[3], 4);
    encoder.set_input_array(inputs[4], 5);
    encoder.set_bytes(offset_, 6);
    encoder.set_bytes(total, 7);
    encoder.set_bytes(M, 8);
    encoder.set_bytes(H, 9);
    encoder.set_bytes(D, 10);
    encoder.dispatch_threads(MTL::Size(blocks * 256, H, 1), MTL::Size(256, 1, 1));
  }

  const char* name() const override { return "QKBlockStore"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    return offset_ == static_cast<const QKBlockStore&>(other).offset_;
  }

 private:
  uint32_t offset_;
};

std::vector<mx::array> qk_block_store(
    const mx::array& qkv, const mx::array& wq, const mx::array& wk,
    const mx::array& cos, const mx::array& sin,
    const mx::array& cache_k_i8, const mx::array& cache_k_scale,
    const mx::array& cache_v, uint32_t offset, mx::StreamOrDevice s = {}) {
  auto stream = mx::to_stream(s);
  return mx::array::make_arrays(
      {mx::Shape{qkv.shape(0), qkv.shape(2), qkv.shape(3)},
       mx::Shape{qkv.shape(0), qkv.shape(2)},
       cache_k_i8.shape(), cache_k_scale.shape(), cache_v.shape()},
      {mx::int8, mx::float32, mx::int8, mx::float32, mx::float16},
      std::make_shared<QKBlockStore>(stream, offset),
      {qkv, wq, wk, cos, sin, cache_k_i8, cache_k_scale, cache_v});
}

NB_MODULE(megaqwen_ext, m) {
  m.def("echo", [](const mx::array& a) { return a; }, "a"_a);
  m.def("qk_store",
        [](const mx::array& qkv, const mx::array& wq, const mx::array& wk,
           const mx::array& cos, const mx::array& sin,
           const mx::array& cache_k, const mx::array& cache_v,
           uint32_t offset) {
          return qk_store(qkv, wq, wk, cos, sin, cache_k, cache_v, offset);
        },
        "qkv"_a, "wq"_a, "wk"_a, "cos"_a, "sin"_a, "cache_k"_a,
        "cache_v"_a, "offset"_a);
  m.def("qk_block_store",
        [](const mx::array& qkv, const mx::array& wq, const mx::array& wk,
           const mx::array& cos, const mx::array& sin,
           const mx::array& ck, const mx::array& cks, const mx::array& cv,
           uint32_t offset) {
          return qk_block_store(qkv, wq, wk, cos, sin, ck, cks, cv, offset);
        },
        "qkv"_a, "wq"_a, "wk"_a, "cos"_a, "sin"_a, "ck"_a, "cks"_a,
        "cv"_a, "offset"_a);
}
