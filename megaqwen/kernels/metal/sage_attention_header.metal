#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int SAGE_D = 128;
constant constexpr int BQ = 16;
constant constexpr int BKV = 64;
constant constexpr int SGS = 16;
inline float sage_exp(float x) { return fast::exp(min(x, 0.0f)); }
