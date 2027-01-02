// Shared portable Vulkan 1.2 RMSNorm compute kernel template.
// Included by dense_rmsnorm_{f32,f16,bf16}.comp with WEIGHT_DTYPE defined:
//   1 = F32, 2 = F16 (packed u32), 3 = BF16 (packed u32).
//
// Normalizes along the innermost dimension `last_dim` for any outer row count
// `num_rows` (supports 1D [D], 2D [seq, hidden], 3D [seq, heads, head_dim], etc.).
// Matches CPU reference formula:
//   inv_rms = 1.0 / sqrt(sum(x[i] * x[i]) / float(last_dim) + eps)
//   out[i]  = (x[i] * inv_rms) * weight[i]
// Workgroup: 256x1x1 (1 workgroup per row), 1 KiB shared memory, uniform barriers.

#include "dense_decode.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) readonly buffer InputX {
    float x_data[];
};

#if WEIGHT_DTYPE == 1
layout(std430, set = 0, binding = 1) readonly buffer WeightW {
    float w_f32[];
};
#else
layout(std430, set = 0, binding = 1) readonly buffer WeightW {
    uint w_packed[];
};
#endif

layout(std430, set = 0, binding = 2) writeonly buffer OutputY {
    float out_data[];
};

layout(push_constant) uniform PushConstants {
    uint num_rows;
    uint last_dim;
    uint x_offset;
    float eps;
    uint grid_x;
} pc;

shared float s_sum[256];

float load_norm_weight(uint col) {
#if WEIGHT_DTYPE == 1
    return w_f32[col];
#elif WEIGHT_DTYPE == 2
    return decode_f16_from_word(w_packed[col >> 1u], col & 1u);
#elif WEIGHT_DTYPE == 3
    return decode_bf16_from_word(w_packed[col >> 1u], col & 1u);
#endif
}

void main() {
    uint row = gl_WorkGroupID.y * pc.grid_x + gl_WorkGroupID.x;
    // Uniform across the entire workgroup (depends solely on gl_WorkGroupID).
    if (row >= pc.num_rows) {
        return;
    }

    uint tid = gl_LocalInvocationID.x;
    uint row_base = row * pc.last_dim;

    float local_sq = 0.0;
    for (uint col = tid; col < pc.last_dim; col += 256u) {
        float xv = x_data[pc.x_offset + row_base + col];
        local_sq += xv * xv;
    }

    s_sum[tid] = local_sq;
    barrier();

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        barrier();
    }

    if (tid == 0u) {
        float mean_sq = s_sum[0] / float(pc.last_dim);
        s_sum[0] = 1.0 / sqrt(mean_sq + pc.eps);
    }
    barrier();

    float inv_rms = s_sum[0];
    for (uint col = tid; col < pc.last_dim; col += 256u) {
        float xv = x_data[pc.x_offset + row_base + col];
        float g = load_norm_weight(col);
        out_data[row_base + col] = (xv * inv_rms) * g;
    }
}
