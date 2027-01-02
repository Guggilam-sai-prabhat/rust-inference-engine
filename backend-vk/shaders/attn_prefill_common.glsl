// Shared portable Vulkan 1.2 tiled causal grouped-query prefill attention
// kernel template with numerically stable bounded-memory FP32 online softmax.
//
// Included by:
//   - attn_prefill_token_major.comp (`#define KV_HEAD_MAJOR 0`, uncached causal_gqa)
//   - attn_prefill_head_major.comp  (`#define KV_HEAD_MAJOR 1`, cached causal_gqa)
//
// Tile geometry:
//   BQ = 4 query rows per workgroup (for 1 query head qh)
//   BC = 8 key/value positions per KV tile
//   WG = 64x1x1 threads
//   Shared memory = 12,720 bytes (~12.4 KiB < 16 KiB Vulkan 1.2 mandatory min, < 32 KiB Intel SLM)
//   Global attention score scratch = 0 bytes (strictly bounded memory)
//
// Causal masking:
//   Query row r in 0..bq has absolute position abs_q = start_pos + q0 + r.
//   Visible keys are strictly k_pos <= abs_q (0 <= k_pos < abs_q + 1).
//   Fully masked future KV tiles are skipped completely; masked future K/V lanes
//   are NEVER read into QK scores or PV accumulation (immune to NaN/Inf in future tokens).
//   All workgroup barriers are strictly uniform.

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(std430, set = 0, binding = 0) readonly buffer QBuf {
    float q_data[];
};

layout(std430, set = 0, binding = 1) readonly buffer KBuf {
    float k_data[];
};

layout(std430, set = 0, binding = 2) readonly buffer VBuf {
    float v_data[];
};

layout(std430, set = 0, binding = 3) writeonly buffer OutBuf {
    float out_data[];
};

layout(std430, set = 0, binding = 4) buffer StatusBuf {
    uint status_flags[];
};

layout(push_constant) uniform PushConstants {
    uint q_seq;
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint start_pos;
    uint kv_stride_tokens;
    float scale;
    uint q_offset;
    uint k_offset;
    uint v_offset;
    uint grid_x;
    uint _pad;
} pc;

const uint MAX_HEAD_DIM = 256u;
const uint TILE_BQ = 4u;
const uint TILE_BC = 8u;
const float EXP_UNDERFLOW_LIMIT = -88.722839;

shared float s_q[TILE_BQ * MAX_HEAD_DIM];
shared float s_kv[TILE_BC * MAX_HEAD_DIM];
shared float s_part[TILE_BQ * TILE_BC][2];
shared float s_weights[TILE_BQ][TILE_BC];
shared float s_alpha[TILE_BQ];
shared float s_inv_sum[TILE_BQ];
shared uint s_row_valid[TILE_BQ];

float safe_exp_nonpos(float diff) {
    if (diff < EXP_UNDERFLOW_LIMIT) {
        return 0.0;
    }
    return exp(diff);
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wg_linear = gl_WorkGroupID.y * pc.grid_x + gl_WorkGroupID.x;

    // Uniform validation before any barrier.
    if (pc.q_seq == 0u || pc.q_heads == 0u || pc.kv_heads == 0u || pc.head_dim == 0u || pc.head_dim > MAX_HEAD_DIM) {
        if (tid == 0u && wg_linear == 0u) {
            atomicOr(status_flags[0], 4u);
        }
        return;
    }

    uint num_q_blocks = (pc.q_seq + (TILE_BQ - 1u)) / TILE_BQ;
    uint total_wgs = pc.q_heads * num_q_blocks;
    if (wg_linear >= total_wgs) {
        return;
    }

    uint qh = wg_linear / num_q_blocks;
    uint qb = wg_linear - qh * num_q_blocks;
    uint q0 = qb * TILE_BQ;
    uint bq = min(TILE_BQ, pc.q_seq - q0);

    uint group_size = pc.q_heads / pc.kv_heads;
    uint kvh = qh / group_size;
    uint q_row_stride = pc.q_heads * pc.head_dim;

    // Load Q block [q0..q0+bq, qh, 0..head_dim) into shared memory.
    for (uint r = 0u; r < bq; ++r) {
        uint src_base = pc.q_offset + (q0 + r) * q_row_stride + qh * pc.head_dim;
        uint dst_base = r * pc.head_dim;
        for (uint d = tid; d < pc.head_dim; d += 64u) {
            s_q[dst_base + d] = q_data[src_base + d];
        }
    }
    barrier();

    // Per-thread FP32 output accumulators for bq <= 4 query rows x 4 strided head_dim lanes.
    float acc[TILE_BQ][4];
    for (uint r = 0u; r < TILE_BQ; ++r) {
        acc[r][0] = 0.0;
        acc[r][1] = 0.0;
        acc[r][2] = 0.0;
        acc[r][3] = 0.0;
    }

    // Online softmax state: thread tid in 0..bq owns row r == tid.
    float my_running_max = 0.0;
    float my_running_sum = 0.0;
    bool my_has_valid = false;

    // Maximum key count visible to ANY query row in this workgroup (strict causal upper bound).
    uint max_attend = pc.start_pos + q0 + bq;

    uint pair_id = tid >> 1u;   // 0..31 -> (r, j)
    uint half_lane = tid & 1u;  // 0..1
    uint pair_r = pair_id >> 3u; // 0..3
    uint pair_j = pair_id & 7u;  // 0..7

#if KV_HEAD_MAJOR == 1
    uint kv_head_base = kvh * pc.kv_stride_tokens * pc.head_dim;
#else
    uint kv_tok_stride = pc.kv_heads * pc.head_dim;
    uint kv_head_off = kvh * pc.head_dim;
#endif

    for (uint k0 = 0u; k0 < max_attend; k0 += TILE_BC) {
        uint tile_len = min(TILE_BC, max_attend - k0);
        uint tile_elems = tile_len * pc.head_dim;

        // 1. Cooperatively load K tile [k0..k0+tile_len, kvh, 0..head_dim).
#if KV_HEAD_MAJOR == 1
        uint k_tile_base = pc.k_offset + kv_head_base + k0 * pc.head_dim;
        for (uint e = tid; e < tile_elems; e += 64u) {
            s_kv[e] = k_data[k_tile_base + e];
        }
#else
        for (uint e = tid; e < tile_elems; e += 64u) {
            uint j = e / pc.head_dim;
            uint d = e - j * pc.head_dim;
            uint src = pc.k_offset + (k0 + j) * kv_tok_stride + kv_head_off + d;
            s_kv[e] = k_data[src];
        }
#endif
        barrier();

        // 2. Compute causally valid Q*K^T partial dot products (2 threads per (r, j) pair).
        float partial = 0.0;
        if (pair_r < bq && pair_j < tile_len) {
            uint abs_q = pc.start_pos + q0 + pair_r;
            uint k_pos = k0 + pair_j;
            if (k_pos <= abs_q) {
                uint q_off = pair_r * pc.head_dim;
                uint k_off = pair_j * pc.head_dim;
                for (uint d = half_lane; d < pc.head_dim; d += 2u) {
                    partial += s_q[q_off + d] * s_kv[k_off + d];
                }
            }
        }
        s_part[pair_id][half_lane] = partial;
        barrier();

        // 3. Threads 0..bq update online softmax state independently per query row.
        if (tid < TILE_BQ) {
            if (tid >= bq) {
                s_row_valid[tid] = 0u;
                s_alpha[tid] = 1.0;
            } else {
                uint abs_q = pc.start_pos + q0 + tid;
                uint row_valid = (k0 <= abs_q) ? min(tile_len, abs_q - k0 + 1u) : 0u;
                if (row_valid == 0u) {
                    // Fully masked future tile for this row: leave running state untouched.
                    s_row_valid[tid] = 0u;
                    s_alpha[tid] = 1.0;
                } else {
                    float scores[TILE_BC];
                    bool found_finite_or_pos = false;
                    float tile_max = 0.0;
                    uint row_pair_base = tid * TILE_BC;
                    for (uint j = 0u; j < row_valid; ++j) {
                        float sc = (s_part[row_pair_base + j][0] + s_part[row_pair_base + j][1]) * pc.scale;
                        if (isnan(sc) || isinf(sc)) {
                            atomicOr(status_flags[0], 1u);
                        }
                        scores[j] = sc;
                        if (!(isinf(sc) && sc < 0.0)) {
                            if (!found_finite_or_pos || sc > tile_max) {
                                tile_max = sc;
                                found_finite_or_pos = true;
                            }
                        }
                    }

                    if (!found_finite_or_pos) {
                        s_row_valid[tid] = 0u;
                        s_alpha[tid] = 1.0;
                    } else {
                        float new_max = my_has_valid ? max(my_running_max, tile_max) : tile_max;
                        float alpha = my_has_valid ? safe_exp_nonpos(my_running_max - new_max) : 0.0;
                        float tile_sum = 0.0;
                        for (uint j = 0u; j < row_valid; ++j) {
                            float sc = scores[j];
                            float w = (isinf(sc) && sc < 0.0) ? 0.0 : safe_exp_nonpos(sc - new_max);
                            s_weights[tid][j] = w;
                            tile_sum += w;
                        }
                        my_running_sum = my_has_valid ? (my_running_sum * alpha + tile_sum) : tile_sum;
                        my_running_max = new_max;
                        my_has_valid = true;
                        s_alpha[tid] = alpha;
                        s_row_valid[tid] = row_valid;
                    }
                }
            }
        }
        barrier();

        // 4. Cooperatively load V tile [k0..k0+tile_len, kvh, 0..head_dim).
#if KV_HEAD_MAJOR == 1
        uint v_tile_base = pc.v_offset + kv_head_base + k0 * pc.head_dim;
        for (uint e = tid; e < tile_elems; e += 64u) {
            s_kv[e] = v_data[v_tile_base + e];
        }
#else
        for (uint e = tid; e < tile_elems; e += 64u) {
            uint j = e / pc.head_dim;
            uint d = e - j * pc.head_dim;
            uint src = pc.v_offset + (k0 + j) * kv_tok_stride + kv_head_off + d;
            s_kv[e] = v_data[src];
        }
#endif
        barrier();

        // 5. Fold only causally valid V positions [0..row_valid) into each row's accumulator.
        for (uint r = 0u; r < bq; ++r) {
            uint rv = s_row_valid[r];
            if (rv == 0u) {
                continue;
            }
            float a = s_alpha[r];
            uint d0 = tid;
            if (d0 < pc.head_dim) {
                float v = acc[r][0] * a;
                for (uint j = 0u; j < rv; ++j) {
                    v += s_weights[r][j] * s_kv[j * pc.head_dim + d0];
                }
                acc[r][0] = v;
            }
            uint d1 = tid + 64u;
            if (d1 < pc.head_dim) {
                float v = acc[r][1] * a;
                for (uint j = 0u; j < rv; ++j) {
                    v += s_weights[r][j] * s_kv[j * pc.head_dim + d1];
                }
                acc[r][1] = v;
            }
            uint d2 = tid + 128u;
            if (d2 < pc.head_dim) {
                float v = acc[r][2] * a;
                for (uint j = 0u; j < rv; ++j) {
                    v += s_weights[r][j] * s_kv[j * pc.head_dim + d2];
                }
                acc[r][2] = v;
            }
            uint d3 = tid + 192u;
            if (d3 < pc.head_dim) {
                float v = acc[r][3] * a;
                for (uint j = 0u; j < rv; ++j) {
                    v += s_weights[r][j] * s_kv[j * pc.head_dim + d3];
                }
                acc[r][3] = v;
            }
        }
        barrier();
    }

    // 6. Final per-row normalization.
    if (tid < bq) {
        if (!my_has_valid || !(my_running_sum > 0.0) || isnan(my_running_sum) || isinf(my_running_sum)) {
            s_inv_sum[tid] = 0.0;
            atomicOr(status_flags[0], 2u);
        } else {
            s_inv_sum[tid] = 1.0 / my_running_sum;
        }
    }
    barrier();

    for (uint r = 0u; r < bq; ++r) {
        float inv_sum = s_inv_sum[r];
        uint out_base = (q0 + r) * q_row_stride + qh * pc.head_dim;

        uint d0 = tid;
        if (d0 < pc.head_dim) {
            float val = acc[r][0] * inv_sum;
            if (isnan(val) || isinf(val)) {
                atomicOr(status_flags[0], 1u);
            }
            out_data[out_base + d0] = val;
        }
        uint d1 = tid + 64u;
        if (d1 < pc.head_dim) {
            float val = acc[r][1] * inv_sum;
            if (isnan(val) || isinf(val)) {
                atomicOr(status_flags[0], 1u);
            }
            out_data[out_base + d1] = val;
        }
        uint d2 = tid + 128u;
        if (d2 < pc.head_dim) {
            float val = acc[r][2] * inv_sum;
            if (isnan(val) || isinf(val)) {
                atomicOr(status_flags[0], 1u);
            }
            out_data[out_base + d2] = val;
        }
        uint d3 = tid + 192u;
        if (d3 < pc.head_dim) {
            float val = acc[r][3] * inv_sum;
            if (isnan(val) || isinf(val)) {
                atomicOr(status_flags[0], 1u);
            }
            out_data[out_base + d3] = val;
        }
    }
}
