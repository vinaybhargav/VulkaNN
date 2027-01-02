#ifndef VULKANN_KERNEL_PARAMS_H
#define VULKANN_KERNEL_PARAMS_H

#ifdef __cplusplus
#include <cstdint>
namespace vulkann
{
using vk_u32 = uint32_t;
using vk_i32 = int32_t;
using vk_f32 = float;
#else
#define vk_u32 uint
#define vk_i32 int
#define vk_f32 float
#endif

struct AdamParams
{
    vk_u32 numel;
    vk_u32 groups_x;
    vk_f32 lr;
    vk_f32 beta1;
    vk_f32 beta2;
    vk_f32 eps;
    vk_f32 weight_decay;
    vk_u32 decoupled;
    vk_f32 bias_c1;
    vk_f32 bias_c2;
};

struct SgdParams
{
    vk_u32 numel;
    vk_u32 groups_x;
    vk_f32 lr;
    vk_f32 momentum;
    vk_f32 dampening;
    vk_f32 weight_decay;
    vk_u32 nesterov;
    vk_u32 first_step;
};

struct RandomParams
{
    vk_u32 numel;
    vk_u32 seed_lo;
    vk_u32 seed_hi;
    vk_u32 offset;
    vk_f32 p1;
    vk_f32 p2;
    vk_u32 mode;
};

struct AutodiffParams
{
    vk_u32 total_elements;
    vk_u32 op_type;
    vk_f32 param;
    vk_u32 _pad;
};

struct UnaryParams
{
    vk_u32 num_vec4;
    vk_u32 op_type;
    vk_f32 param1;
    vk_f32 param2;
};

struct UnaryScalarParams
{
    vk_u32 total_elements;
    vk_u32 op_type;
    vk_f32 param1;
    vk_f32 param2;
};

struct BinaryVec4Params
{
    vk_u32 num_vec4;
    vk_u32 op_type;
    vk_f32 scalar_b;
    vk_u32 is_b_scalar;
};

struct BinaryBroadcastParams
{
    vk_u32 total_elements;
    vk_u32 op_type;
    vk_u32 ndim;
    vk_u32 is_b_scalar;
    vk_f32 scalar_b;
    vk_u32 offsetA;
    vk_u32 offsetB;
    vk_u32 shape[6];
    vk_u32 strideA[6];
    vk_u32 strideB[6];
};

struct CopyStridedParams
{
    vk_u32 total_elements;
    vk_u32 ndim;
    vk_u32 src_offset;
    vk_u32 elem_bytes;
    vk_u32 shape[6];
    vk_u32 src_stride[6];
};

struct CastParams
{
    vk_u32 total_elements;
    vk_u32 src_dtype;
    vk_u32 dst_dtype;
    vk_u32 src_offset;
    vk_u32 ndim;
    vk_u32 shape[6];
    vk_u32 src_stride[6];
};

struct GemmParams
{
    vk_u32 M;
    vk_u32 N;
    vk_u32 K;
    vk_u32 batch_count;
    vk_u32 strideA_b;
    vk_u32 strideA_m;
    vk_u32 strideA_k;
    vk_u32 strideB_b;
    vk_u32 strideB_k;
    vk_u32 strideB_n;
    vk_u32 strideC_b;
    vk_u32 strideC_m;
    vk_u32 strideC_n;
    vk_u32 has_bias;
    vk_u32 offsetA;
    vk_u32 offsetB;
    vk_u32 offsetC;
};

struct QuantGemmParams
{
    vk_u32 M;
    vk_u32 N;
    vk_u32 K;
    vk_u32 group_size;
    vk_u32 bits;
    vk_u32 has_bias;
};

struct QuantizePackParams
{
    vk_u32 N;
    vk_u32 K;
    vk_u32 group_size;
    vk_u32 bits;
};

struct AmpCheckParams
{
    vk_u32 total_elements;
    vk_f32 inv_scale;
};

struct ReductionParams
{
    vk_u32 num_rows;
    vk_u32 cols;
    vk_u32 op_type;
};

struct GenericReductionParams
{
    vk_u32 outer;
    vk_u32 dim_size;
    vk_u32 inner;
    vk_u32 op_type;
};

struct SoftmaxParams
{
    vk_u32 num_rows;
    vk_u32 cols;
    vk_u32 is_log_softmax;
};

struct CrossEntropyParams
{
    vk_u32 rows;
    vk_u32 cols;
    vk_u32 mode;
    vk_u32 has_grad_buf;
    vk_u32 g_is_scalar;
    vk_f32 scale;
};

struct EmbeddingParams
{
    vk_u32 num_indices;
    vk_u32 embedding_dim;
    vk_u32 num_embeddings;
    vk_i32 padding_idx;
};

struct LayerNormParams
{
    vk_u32 num_rows;
    vk_u32 cols;
    vk_f32 eps;
    vk_u32 has_affine;
};

struct BatchNormParams
{
    vk_u32 N;
    vk_u32 C;
    vk_u32 L;
    vk_f32 eps;
    vk_f32 momentum;
    vk_u32 training;
    vk_u32 has_affine;
    vk_u32 _pad;
};

struct GroupNormParams
{
    vk_u32 N;
    vk_u32 C;
    vk_u32 G;
    vk_u32 L;
    vk_f32 eps;
    vk_u32 has_affine;
};

struct Conv2dParams
{
    vk_u32 N;
    vk_u32 C_in;
    vk_u32 H_in;
    vk_u32 W_in;
    vk_u32 C_out;
    vk_u32 H_out;
    vk_u32 W_out;
    vk_u32 kH;
    vk_u32 kW;
    vk_u32 stride_h;
    vk_u32 stride_w;
    vk_u32 pad_h;
    vk_u32 pad_w;
    vk_u32 has_bias;
};

struct Conv2dBackwardParams
{
    vk_u32 N;
    vk_u32 C_in;
    vk_u32 H_in;
    vk_u32 W_in;
    vk_u32 C_out;
    vk_u32 H_out;
    vk_u32 W_out;
    vk_u32 kH;
    vk_u32 kW;
    vk_u32 stride_h;
    vk_u32 stride_w;
    vk_u32 pad_h;
    vk_u32 pad_w;
};

struct GroupedConvParams
{
    vk_u32 N;
    vk_u32 C_in;
    vk_u32 H_in;
    vk_u32 W_in;
    vk_u32 C_out;
    vk_u32 H_out;
    vk_u32 W_out;
    vk_u32 kH;
    vk_u32 kW;
    vk_u32 stride_h;
    vk_u32 stride_w;
    vk_u32 pad_h;
    vk_u32 pad_w;
    vk_u32 groups;
    vk_u32 has_bias;
};

struct Im2ColParams
{
    vk_u32 N;
    vk_u32 C_in;
    vk_u32 H_in;
    vk_u32 W_in;
    vk_u32 H_out;
    vk_u32 W_out;
    vk_u32 kH;
    vk_u32 kW;
    vk_u32 stride_h;
    vk_u32 stride_w;
    vk_u32 pad_h;
    vk_u32 pad_w;
};

struct MaxPool2dParams
{
    vk_u32 N;
    vk_u32 C;
    vk_u32 H_in;
    vk_u32 W_in;
    vk_u32 H_out;
    vk_u32 W_out;
    vk_u32 kH;
    vk_u32 kW;
    vk_u32 stride_h;
    vk_u32 stride_w;
    vk_u32 pad_h;
    vk_u32 pad_w;
};

struct MaxPool2dBackwardParams
{
    vk_u32 N;
    vk_u32 C;
    vk_u32 H_in;
    vk_u32 W_in;
    vk_u32 H_out;
    vk_u32 W_out;
    vk_u32 kH;
    vk_u32 kW;
    vk_u32 stride_h;
    vk_u32 stride_w;
    vk_u32 pad_h;
    vk_u32 pad_w;
};

struct AvgPool2dParams
{
    vk_u32 N;
    vk_u32 C;
    vk_u32 H_in;
    vk_u32 W_in;
    vk_u32 H_out;
    vk_u32 W_out;
    vk_u32 kH;
    vk_u32 kW;
    vk_u32 stride_h;
    vk_u32 stride_w;
    vk_u32 pad_h;
    vk_u32 pad_w;
    vk_u32 count_include_pad;
    vk_u32 is_adaptive;
};

struct WhereParams
{
    vk_u32 total_elements;
    vk_u32 ndim;
    vk_u32 offsetC;
    vk_u32 offsetA;
    vk_u32 offsetB;
    vk_u32 shape[6];
    vk_u32 strideC[6];
    vk_u32 strideA[6];
    vk_u32 strideB[6];
};

struct MaskedFillParams
{
    vk_u32 total_elements;
    vk_u32 ndim;
    vk_f32 fill_value;
    vk_u32 offsetX;
    vk_u32 offsetM;
    vk_u32 shape[6];
    vk_u32 strideX[6];
    vk_u32 strideM[6];
};

struct GatherScatterParams
{
    vk_u32 total_elements;
    vk_u32 ndim;
    vk_u32 dim;
    vk_u32 dim_size_target;
    vk_u32 offsetA;
    vk_u32 offsetIdx;
    vk_u32 offsetB;
    vk_f32 scalar_val;
    vk_u32 shape[6];
    vk_u32 strideA[6];
    vk_u32 strideIdx[6];
    vk_u32 strideB[6];
};

struct SliceCopyParams
{
    vk_u32 total_elements;
    vk_u32 ndim;
    vk_u32 elem_bytes;
    vk_u32 src_offset;
    vk_u32 dst_offset;
    vk_u32 src_shape[6];
    vk_u32 src_stride[6];
    vk_u32 dst_stride[6];
};

struct PadParams
{
    vk_u32 total_elements;
    vk_u32 ndim;
    vk_u32 mode;
    vk_f32 pad_value;
    vk_u32 src_offset;
    vk_u32 in_shape[6];
    vk_u32 out_shape[6];
    vk_u32 in_stride[6];
    vk_u32 pad_before[6];
};

struct TriFlipRollParams
{
    vk_u32 total_elements;
    vk_u32 ndim;
    vk_u32 mode;
    vk_i32 param;
    vk_u32 src_offset;
    vk_u32 shape[6];
    vk_u32 src_stride[6];
    vk_i32 shifts[6];
};

struct ScanSortParams
{
    vk_u32 total_slices;
    vk_u32 dim_size;
    vk_u32 inner_size;
    vk_u32 mode;
    vk_u32 out_k;
    vk_u32 src_offset;
    vk_u32 pad_pow2;
    vk_u32 _pad;
};

struct SnakeParams
{
    vk_u32 total_elements;
    vk_u32 channels;
    vk_u32 inner_size;
    vk_u32 has_beta;
    vk_u32 log_scale;
    vk_u32 is_scalar_a;
    vk_u32 mode;
    vk_u32 has_gamma;
    vk_f32 scalar_a;
    vk_f32 scalar_gamma;
    vk_f32 eps;
};

struct SSMParams
{
    vk_u32 B;
    vk_u32 D;
    vk_u32 L;
    vk_u32 N;
    vk_u32 has_D;
    vk_u32 has_z;
};

struct FlashAttnParams
{
    vk_u32 B;
    vk_u32 H_q;
    vk_u32 H_kv;
    vk_u32 S_q;
    vk_u32 S_k;
    vk_u32 D;
    vk_u32 is_causal;
    vk_f32 scale;
};

struct RoPEParams
{
    vk_u32 total_pairs;
    vk_u32 H;
    vk_u32 S;
    vk_u32 half_D;
    vk_u32 cos_stride_s;
    vk_u32 seq_dim;
    vk_u32 is_backward;
};

struct GLUParams
{
    vk_u32 total_elements;
    vk_u32 mode;
};

#ifdef __cplusplus
} // namespace vulkann
#endif

#endif // VULKANN_KERNEL_PARAMS_H
