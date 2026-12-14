// M5 MetalPerformancePrimitives (mpp::tensor_ops) 4:1 GQA FlashAttention
// Forward + LSE and Deterministic Atomic-Free Backward for Krea 2 Training.
//
// Layout: All Q, O, dO, dQ are BF16 [B, L_pad, HQ, 128] (HQ = 48).
//         All K, V, dK, dV are BF16 [B, L_pad, HK, 128] (HK = 12, HQ == 4 * HK).
//         LSE and Delta are FP32 [B, HQ, L_pad].
//         valid_mask is uchar [B, L_pad] (1 = valid token, 0 = padded/masked).
//         L_pad is guaranteed by the caller to be a multiple of 16 (BQ = BK = 16).
//
// Compile-time specialization:
//   #define HAS_MASK 0  -> unmasked fast path (zero mask reads/branches)
//   #define HAS_MASK 1  -> masked path using simd_ballot 16-bit masks

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int D = 128;
constant constexpr int BQ = 16;
constant constexpr int BK = 16;
constant constexpr int SG = 4; // 128 threads/threadgroup
constant constexpr float INV_SQRT_D = 0.08838834764831845f;        // 1 / sqrt(128)
constant constexpr float LOG2_E = 1.4426950408889634f;             // log2(e)
constant constexpr float LOG2_SCALE = LOG2_E * INV_SQRT_D;         // log2(e) / sqrt(128)

#ifndef HAS_MASK
#define HAS_MASK 1
#endif

// -----------------------------------------------------------------------------
// 1. Forward + base-2 LSE: O = softmax(Q K^T / sqrt(128)) V
//    Grid: (128 * (L_pad / 16), HK, B), Threadgroup: (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void flash_gqa_fwd_lse(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const uchar* valid_mask [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    device float* lse [[buffer(5)]],
    constant int& length [[buffer(6)]],
    constant int& hk_count [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_simdgroup]]
) {
    const int hq_count = hk_count * 4;
    const int q_stride = hq_count * D;
    const int kv_stride = hk_count * D;

    const int i0 = int(gid.x) * BQ;
    const int hk = int(gid.y);
    const int hq = hk * 4 + int(sg);
    const int b = int(gid.z);
    if (i0 >= length) return;

    const size_t batch_base = size_t(b) * size_t(length);
    const size_t q_offset = (batch_base + size_t(i0)) * size_t(q_stride) + size_t(hq * D);
    const size_t kv_base = batch_base * size_t(kv_stride) + size_t(hk * D);
    const size_t lse_base = (size_t(b * hq_count + hq) * size_t(length)) + size_t(i0);

#if HAS_MASK
    const bool my_q_ok = (tid < uint(BQ)) && (valid_mask[batch_base + size_t(i0) + tid] != 0);
    const uint q_bits = uint(simd_vote::vote_t(simd_ballot(my_q_ok)));
    if (q_bits == 0u) {
        for (int idx = int(tid); idx < BQ * D; idx += 32) {
            int r = idx / D;
            int d = idx % D;
            out[q_offset + size_t(r) * size_t(q_stride) + size_t(d)] = bfloat(0.0f);
        }
        if (tid < uint(BQ)) {
            lse[lse_base + tid] = -INFINITY;
        }
        return;
    }
#endif

    auto Q = tensor(const_cast<device bfloat*>(q + q_offset),
                    dextents<int, 2>{D, BQ}, array<int, 2>{1, q_stride});
    auto K = tensor(const_cast<device bfloat*>(k + kv_base),
                    dextents<int, 2>{D, length}, array<int, 2>{1, kv_stride});
    auto V = tensor(const_cast<device bfloat*>(v + kv_base),
                    dextents<int, 2>{D, length}, array<int, 2>{1, kv_stride});
    auto O = tensor(out + q_offset,
                    dextents<int, 2>{D, BQ}, array<int, 2>{1, q_stride});

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false);
    constexpr auto pv_desc = matmul2d_descriptor(
        BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto scores = qk_op.template get_destination_cooperative_tensor<decltype(Q), decltype(K), float>();
    auto probs = qk_op.template get_destination_cooperative_tensor<decltype(Q), decltype(K), bfloat>();
    auto acc = pv_op.template get_destination_cooperative_tensor<decltype(Q), decltype(V), float>();

    auto peak = qk_op.template get_row_reduction_destination_cooperative_tensor<decltype(Q), decltype(K), float>();
    auto mass = qk_op.template get_row_reduction_destination_cooperative_tensor<decltype(Q), decltype(K), float>();
    auto tile = qk_op.template get_row_reduction_destination_cooperative_tensor<decltype(Q), decltype(K), float>();
    auto correction = qk_op.template get_row_reduction_destination_cooperative_tensor<decltype(Q), decltype(K), float>();

    threadgroup float row_mem[SG][BQ];
    auto R = tensor(row_mem[sg], dextents<int, 1>{BQ}, array<int, 1>{1});
    const bool direct_score_rows = is_iterator_compatible(scores, peak);
    const bool direct_output_rows = is_iterator_compatible(acc, correction);

    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < peak.get_capacity(); ++i) {
        peak[i] = -INFINITY;
        mass[i] = 0.0f;
    }

    auto q_reg = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto qt_init = Q.slice<D, BQ>(0, 0);
    q_reg.load(qt_init);

    #pragma clang loop unroll(disable)
    for (int j0 = 0; j0 < length; j0 += BK) {
#if HAS_MASK
        const bool my_k_ok = (tid < uint(BK)) && (valid_mask[batch_base + size_t(j0) + tid] != 0);
        const uint k_bits = uint(simd_vote::vote_t(simd_ballot(my_k_ok)));
        if (k_bits == 0u) continue;
#endif
        auto kt = K.slice<D, BK>(0, j0);
        auto vt = V.slice<D, BK>(0, j0);
        qk_op.run(q_reg, kt, scores);

        #pragma clang loop unroll(full)
        for (int i = 0; i < scores.get_capacity(); ++i) {
#if HAS_MASK
            auto coord = scores.get_multidimensional_index(i); // [0]=k_col, [1]=q_row
            bool v_ok = (((q_bits >> uint(coord[1])) & (k_bits >> uint(coord[0]))) & 1u) != 0u;
            scores[i] = v_ok ? (scores[i] * LOG2_SCALE) : -INFINITY;
#else
            scores[i] *= LOG2_SCALE;
#endif
        }

        reduce_rows(scores, tile, reduction_operation::max, -INFINITY);
        #pragma clang loop unroll(full)
        for (int i = 0; i < peak.get_capacity(); ++i) {
            const float next = max(peak[i], tile[i]);
            correction[i] = (next == -INFINITY) ? 0.0f : exp2(peak[i] - next);
            peak[i] = next;
        }

        if (!direct_score_rows) {
            peak.store(R);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < scores.get_capacity(); ++i) {
            float m = direct_score_rows ? *peak.map_iterator(scores.get_iterator(i))
                                        : row_mem[sg][scores.get_multidimensional_index(i)[1]];
            float p = (m == -INFINITY) ? 0.0f : exp2(scores[i] - m);
            scores[i] = p;
            probs[i] = bfloat(p);
        }

        reduce_rows(scores, tile, reduction_operation::sum, 0.0f);
        #pragma clang loop unroll(full)
        for (int i = 0; i < mass.get_capacity(); ++i) {
            mass[i] = fma(mass[i], correction[i], tile[i]);
        }

        if (!direct_output_rows) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            correction.store(R);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < acc.get_capacity(); ++i) {
            float r = direct_output_rows ? *correction.map_iterator(acc.get_iterator(i))
                                         : row_mem[sg][acc.get_multidimensional_index(i)[1]];
            acc[i] *= r;
        }
        if (!direct_score_rows || !direct_output_rows) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto p_in = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(probs);
        pv_op.run(p_in, vt, acc);
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float peak_mem[SG][BQ];
    auto P_row = tensor(peak_mem[sg], dextents<int, 1>{BQ}, array<int, 1>{1});
    peak.store(P_row);
    mass.store(R);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(BQ)) {
        float m = peak_mem[sg][tid];
        float z = row_mem[sg][tid];
#if HAS_MASK
        bool q_ok = ((q_bits >> tid) & 1u) != 0u;
        lse[lse_base + tid] = (q_ok && z > 0.0f && m > -INFINITY) ? (m + log2(z)) : -INFINITY;
#else
        lse[lse_base + tid] = (z > 0.0f && m > -INFINITY) ? (m + log2(z)) : -INFINITY;
#endif
    }

    auto result = pv_op.template get_destination_cooperative_tensor<decltype(Q), decltype(V), bfloat>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) {
        int q_r = int(acc.get_multidimensional_index(i)[1]);
        float z = row_mem[sg][q_r];
        result[i] = (z > 0.0f) ? bfloat(acc[i] / z) : bfloat(0.0f);
    }
    result.store(O);
}

// -----------------------------------------------------------------------------
// 2. Backward Prepass: Delta[b, hq, i] = sum_{d=0..127} float(dO) * float(O)
//    Grid: (32 * L_pad, HQ, B), Threadgroup: (32, 1, 1)
// -----------------------------------------------------------------------------
kernel void flash_gqa_bwd_delta(
    device const bfloat* do_buf [[buffer(0)]],
    device const bfloat* out_buf [[buffer(1)]],
    device const uchar* valid_mask [[buffer(2)]],
    device float* delta [[buffer(3)]],
    constant int& length [[buffer(4)]],
    constant int& hq_count [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_simdgroup]]
) {
    const int row = int(gid.x);
    const int hq = int(gid.y);
    const int b = int(gid.z);
    if (row >= length) return;

    const size_t batch_base = size_t(b) * size_t(length);
#if HAS_MASK
    if (valid_mask[batch_base + size_t(row)] == 0) {
        if (tid == 0) {
            delta[size_t(b * hq_count + hq) * size_t(length) + size_t(row)] = 0.0f;
        }
        return;
    }
#endif

    const size_t base = ((batch_base + size_t(row)) * size_t(hq_count) + size_t(hq)) * size_t(D);
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (int d = int(tid); d < D; d += 32) {
        sum = fma(float(do_buf[base + d]), float(out_buf[base + d]), sum);
    }
    sum = simd_sum(sum);
    if (tid == 0) {
        delta[size_t(b * hq_count + hq) * size_t(length) + size_t(row)] = sum;
    }
}

// -----------------------------------------------------------------------------
// 3. Backward Pass A (KV-stationary, L1-shared Q/dO across 4 adjacent KV tiles):
//    Each SIMD group sg owns j0 = (gid.x * 4 + sg) * 16 for KV head hk and loops
//    over sub = 0..3 (the 4 sibling Q heads hq = 4*hk + sub) in registers!
//    - 4-way L1 cache sharing on Q[hq] and dO[hq] across the 4 SIMD groups
//    - ZERO threadgroup reduction scratch (only 132 bytes shared q_stats!)
//    - ZERO atomics, deterministic sum across the 4 sibling query heads
//    Grid: (128 * ceil(L_pad / 64), HK, B), Threadgroup: (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void flash_gqa_bwd_dkv(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* do_buf [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device const uchar* valid_mask [[buffer(6)]],
    device bfloat* dk_out [[buffer(7)]],
    device bfloat* dv_out [[buffer(8)]],
    constant int& length [[buffer(9)]],
    constant int& hk_count [[buffer(10)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_simdgroup]]
) {
    const int hq_count = hk_count * 4;
    const int q_stride = hq_count * D;
    const int kv_stride = hk_count * D;

    const int j0 = (int(gid.x) * SG + int(sg)) * BK;
    const int hk = int(gid.y);
    const int b = int(gid.z);
    const bool in_bounds = (j0 < length);

    const size_t batch_base = size_t(b) * size_t(length);
    const int safe_j0 = in_bounds ? j0 : 0;
    const size_t kv_offset = (batch_base + size_t(safe_j0)) * size_t(kv_stride) + size_t(hk * D);

#if HAS_MASK
    const bool my_k_ok = in_bounds && (tid < uint(BK)) && (valid_mask[batch_base + size_t(safe_j0) + tid] != 0);
    const uint k_bits = uint(simd_vote::vote_t(simd_ballot(my_k_ok)));
    const bool active_kv = in_bounds && (k_bits != 0u);
    if (in_bounds && !active_kv) {
        for (int idx = int(tid); idx < BK * D; idx += 32) {
            int r = idx / D;
            int d = idx % D;
            dk_out[kv_offset + size_t(r) * size_t(kv_stride) + size_t(d)] = bfloat(0.0f);
            dv_out[kv_offset + size_t(r) * size_t(kv_stride) + size_t(d)] = bfloat(0.0f);
        }
    }
    const uint any_sg_active = simd_sum(active_kv ? 1u : 0u); // uniform per sg; check across threadgroup below
    threadgroup uint tg_active[SG];
    if (tid == 0) tg_active[sg] = any_sg_active;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tg_active[0] | tg_active[1] | tg_active[2] | tg_active[3]) == 0u) return;
#else
    const bool active_kv = in_bounds;
#endif

    auto K_tile = tensor(const_cast<device bfloat*>(k + kv_offset),
                         dextents<int, 2>{D, BK}, array<int, 2>{1, kv_stride});
    auto V_tile = tensor(const_cast<device bfloat*>(v + kv_offset),
                         dextents<int, 2>{D, BK}, array<int, 2>{1, kv_stride});

    constexpr auto kq_desc = matmul2d_descriptor(BK, BQ, D, false, true, false);
    constexpr auto dkv_desc = matmul2d_descriptor(
        BK, D, BQ, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<kq_desc, execution_simdgroup> kq_op;
    matmul2d<dkv_desc, execution_simdgroup> dkv_op;

    using QTensorT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    auto scores_t = kq_op.template get_destination_cooperative_tensor<decltype(K_tile), QTensorT, float>();
    auto dp_t = kq_op.template get_destination_cooperative_tensor<decltype(V_tile), QTensorT, float>();
    auto probs_t = kq_op.template get_destination_cooperative_tensor<decltype(K_tile), QTensorT, bfloat>();
    auto ds_t = kq_op.template get_destination_cooperative_tensor<decltype(V_tile), QTensorT, bfloat>();
    auto acc_dv = dkv_op.template get_destination_cooperative_tensor<decltype(K_tile), QTensorT, float>();
    auto acc_dk = dkv_op.template get_destination_cooperative_tensor<decltype(K_tile), QTensorT, float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < acc_dv.get_capacity(); ++i) {
        acc_dv[i] = 0.0f;
        acc_dk[i] = 0.0f;
    }

    auto kt = K_tile.slice<D, BK>(0, 0);
    auto vt = V_tile.slice<D, BK>(0, 0);

    // 132 bytes shared across all 4 SIMD groups (same hq & i0 at every step)
    threadgroup float q_stats[2][BQ];
#if HAS_MASK
    threadgroup uint q_bits_tg;
#endif

    for (int sub = 0; sub < 4; ++sub) {
        const int hq = hk * 4 + sub;
        const size_t q_base = batch_base * size_t(q_stride) + size_t(hq * D);
        const size_t stat_base = size_t(b * hq_count + hq) * size_t(length);
        auto Q_all = tensor(const_cast<device bfloat*>(q + q_base),
                            dextents<int, 2>{D, length}, array<int, 2>{1, q_stride});
        auto dO_all = tensor(const_cast<device bfloat*>(do_buf + q_base),
                             dextents<int, 2>{D, length}, array<int, 2>{1, q_stride});

        #pragma clang loop unroll(disable)
        for (int i0 = 0; i0 < length; i0 += BQ) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
#if HAS_MASK
                const bool my_q_ok = (tid < uint(BQ)) && (valid_mask[batch_base + size_t(i0) + tid] != 0);
                const uint qb = uint(simd_vote::vote_t(simd_ballot(my_q_ok)));
                if (tid == 0) q_bits_tg = qb;
#endif
                if (tid < uint(BQ)) {
                    q_stats[0][tid] = lse[stat_base + size_t(i0) + tid];
                    q_stats[1][tid] = delta[stat_base + size_t(i0) + tid];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if HAS_MASK
            const uint q_bits = q_bits_tg;
            if (q_bits == 0u) continue;
#endif
            if (active_kv) {
                auto qt = Q_all.slice<D, BQ>(0, i0);
                auto dot = dO_all.slice<D, BQ>(0, i0);
                kq_op.run(kt, qt, scores_t);
                kq_op.run(vt, dot, dp_t);

                #pragma clang loop unroll(full)
                for (int c = 0; c < scores_t.get_capacity(); ++c) {
                    auto coord = scores_t.get_multidimensional_index(c); // [0]=q_col, [1]=k_row
                    int q_c = int(coord[0]);
#if HAS_MASK
                    int k_r = int(coord[1]);
                    bool v_ok = (((q_bits >> uint(q_c)) & (k_bits >> uint(k_r))) & 1u) != 0u;
                    float lse_q = q_stats[0][q_c];
                    float p = (v_ok && lse_q > -INFINITY) ? exp2(scores_t[c] * LOG2_SCALE - lse_q) : 0.0f;
#else
                    float lse_q = q_stats[0][q_c];
                    float p = (lse_q > -INFINITY) ? exp2(scores_t[c] * LOG2_SCALE - lse_q) : 0.0f;
#endif
                    probs_t[c] = bfloat(p);
                    ds_t[c] = bfloat(p * (dp_t[c] - q_stats[1][q_c]) * INV_SQRT_D);
                }

                auto p_in = dkv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(probs_t);
                dkv_op.run(p_in, dot, acc_dv);
                auto ds_in = dkv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(ds_t);
                dkv_op.run(ds_in, qt, acc_dk);
            }
        }
    }

    if (active_kv) {
        auto dv_bf = dkv_op.template get_destination_cooperative_tensor<decltype(K_tile), QTensorT, bfloat>();
        auto dk_bf = dkv_op.template get_destination_cooperative_tensor<decltype(K_tile), QTensorT, bfloat>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < acc_dv.get_capacity(); ++i) {
#if HAS_MASK
            int k_r = int(acc_dv.get_multidimensional_index(i)[1]);
            bool k_ok = ((k_bits >> uint(k_r)) & 1u) != 0u;
            dv_bf[i] = k_ok ? bfloat(acc_dv[i]) : bfloat(0.0f);
            dk_bf[i] = k_ok ? bfloat(acc_dk[i]) : bfloat(0.0f);
#else
            dv_bf[i] = bfloat(acc_dv[i]);
            dk_bf[i] = bfloat(acc_dk[i]);
#endif
        }
        auto dV_dst = tensor(dv_out + kv_offset, dextents<int, 2>{D, BK}, array<int, 2>{1, kv_stride});
        auto dK_dst = tensor(dk_out + kv_offset, dextents<int, 2>{D, BK}, array<int, 2>{1, kv_stride});
        dv_bf.store(dV_dst);
        dk_bf.store(dK_dst);
    }
}

// -----------------------------------------------------------------------------
// 3b. High-Occupancy Register-Fit Split Backward Pass A1 (dV) & A2 (dK) for L % 32 == 0:
//     Splitting acc_dv and acc_dk halves per-thread accumulator registers (128 -> 64),
//     allowing K_tile to reside permanently in cooperative registers (k_reg) across all
//     4 sibling Q heads while doubling BQ from 16 -> 32 (cutting inner-loop iterations
//     and barriers in half, 0.0 bit-exact parity).
//     Grid: (128 * ceil(L_pad / 64), HK, B), Threadgroup: (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void flash_gqa_bwd_dv_bq32(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* do_buf [[buffer(2)]],
    device const float* lse [[buffer(3)]],
    device const uchar* valid_mask [[buffer(4)]],
    device bfloat* dv_out [[buffer(5)]],
    constant int& length [[buffer(6)]],
    constant int& hk_count [[buffer(7)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_simdgroup]]
) {
    constexpr int BQ32 = 32;
    const int hq_count = hk_count * 4;
    const int q_stride = hq_count * D;
    const int kv_stride = hk_count * D;

    const int j0 = (int(gid.x) * SG + int(sg)) * BK;
    const int hk = int(gid.y);
    const int b = int(gid.z);
    const bool in_bounds = (j0 < length);

    const size_t batch_base = size_t(b) * size_t(length);
    const int safe_j0 = in_bounds ? j0 : 0;
    const size_t kv_offset = (batch_base + size_t(safe_j0)) * size_t(kv_stride) + size_t(hk * D);

#if HAS_MASK
    const bool my_k_ok = in_bounds && (tid < uint(BK)) && (valid_mask[batch_base + size_t(safe_j0) + tid] != 0);
    const uint k_bits = uint(simd_vote::vote_t(simd_ballot(my_k_ok)));
    const bool active_kv = in_bounds && (k_bits != 0u);
    if (in_bounds && !active_kv) {
        for (int idx = int(tid); idx < BK * D; idx += 32) {
            int r = idx / D;
            int d = idx % D;
            dv_out[kv_offset + size_t(r) * size_t(kv_stride) + size_t(d)] = bfloat(0.0f);
        }
    }
    const uint any_sg_active = simd_sum(active_kv ? 1u : 0u);
    threadgroup uint tg_active[SG];
    if (tid == 0) tg_active[sg] = any_sg_active;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tg_active[0] | tg_active[1] | tg_active[2] | tg_active[3]) == 0u) return;
#else
    const bool active_kv = in_bounds;
#endif

    auto K_tile = tensor(const_cast<device bfloat*>(k + kv_offset),
                         dextents<int, 2>{D, BK}, array<int, 2>{1, kv_stride});

    constexpr auto kq_desc = matmul2d_descriptor(BK, BQ32, D, false, true, false);
    constexpr auto dkv_desc = matmul2d_descriptor(
        BK, D, BQ32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<kq_desc, execution_simdgroup> kq_op;
    matmul2d<dkv_desc, execution_simdgroup> dkv_op;

    using QTensorT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    auto scores_t = kq_op.template get_destination_cooperative_tensor<decltype(K_tile), QTensorT, float>();
    auto probs_t = kq_op.template get_destination_cooperative_tensor<decltype(K_tile), QTensorT, bfloat>();
    auto acc_dv = dkv_op.template get_destination_cooperative_tensor<decltype(K_tile), QTensorT, float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < acc_dv.get_capacity(); ++i) acc_dv[i] = 0.0f;

    auto k_reg = kq_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    if (active_kv) k_reg.load(K_tile.slice<D, BK>(0, 0));

    threadgroup float lse_tg[BQ32];
#if HAS_MASK
    threadgroup uint q_bits_tg;
#endif

    for (int sub = 0; sub < 4; ++sub) {
        const int hq = hk * 4 + sub;
        const size_t q_base = batch_base * size_t(q_stride) + size_t(hq * D);
        const size_t stat_base = size_t(b * hq_count + hq) * size_t(length);
        auto Q_all = tensor(const_cast<device bfloat*>(q + q_base),
                            dextents<int, 2>{D, length}, array<int, 2>{1, q_stride});
        auto dO_all = tensor(const_cast<device bfloat*>(do_buf + q_base),
                             dextents<int, 2>{D, length}, array<int, 2>{1, q_stride});

        #pragma clang loop unroll(disable)
        for (int i0 = 0; i0 < length; i0 += BQ32) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
#if HAS_MASK
                const bool my_q_ok = (valid_mask[batch_base + size_t(i0) + tid] != 0);
                const uint qb = uint(simd_vote::vote_t(simd_ballot(my_q_ok)));
                if (tid == 0) q_bits_tg = qb;
#endif
                lse_tg[tid] = lse[stat_base + size_t(i0) + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if HAS_MASK
            const uint q_bits = q_bits_tg;
            if (q_bits == 0u) continue;
#endif
            if (active_kv) {
                auto qt = Q_all.slice<D, BQ32>(0, i0);
                auto dot = dO_all.slice<D, BQ32>(0, i0);
                kq_op.run(k_reg, qt, scores_t);

                #pragma clang loop unroll(full)
                for (int c = 0; c < scores_t.get_capacity(); ++c) {
                    auto coord = scores_t.get_multidimensional_index(c); // [0]=q_col, [1]=k_row
                    int q_c = int(coord[0]);
#if HAS_MASK
                    int k_r = int(coord[1]);
                    bool v_ok = (((q_bits >> uint(q_c)) & (k_bits >> uint(k_r))) & 1u) != 0u;
                    float lse_q = lse_tg[q_c];
                    float p = (v_ok && lse_q > -INFINITY) ? exp2(scores_t[c] * LOG2_SCALE - lse_q) : 0.0f;
#else
                    float lse_q = lse_tg[q_c];
                    float p = (lse_q > -INFINITY) ? exp2(scores_t[c] * LOG2_SCALE - lse_q) : 0.0f;
#endif
                    probs_t[c] = bfloat(p);
                }

                auto p_in = dkv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(probs_t);
                dkv_op.run(p_in, dot, acc_dv);
            }
        }
    }

    if (active_kv) {
        auto dv_bf = dkv_op.template get_destination_cooperative_tensor<decltype(K_tile), QTensorT, bfloat>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < acc_dv.get_capacity(); ++i) {
#if HAS_MASK
            int k_r = int(acc_dv.get_multidimensional_index(i)[1]);
            bool k_ok = ((k_bits >> uint(k_r)) & 1u) != 0u;
            dv_bf[i] = k_ok ? bfloat(acc_dv[i]) : bfloat(0.0f);
#else
            dv_bf[i] = bfloat(acc_dv[i]);
#endif
        }
        auto dV_dst = tensor(dv_out + kv_offset, dextents<int, 2>{D, BK}, array<int, 2>{1, kv_stride});
        dv_bf.store(dV_dst);
    }
}

kernel void flash_gqa_bwd_dk_bq32(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* do_buf [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device const uchar* valid_mask [[buffer(6)]],
    device bfloat* dk_out [[buffer(7)]],
    constant int& length [[buffer(8)]],
    constant int& hk_count [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_simdgroup]]
) {
    constexpr int BQ32 = 32;
    const int hq_count = hk_count * 4;
    const int q_stride = hq_count * D;
    const int kv_stride = hk_count * D;

    const int j0 = (int(gid.x) * SG + int(sg)) * BK;
    const int hk = int(gid.y);
    const int b = int(gid.z);
    const bool in_bounds = (j0 < length);

    const size_t batch_base = size_t(b) * size_t(length);
    const int safe_j0 = in_bounds ? j0 : 0;
    const size_t kv_offset = (batch_base + size_t(safe_j0)) * size_t(kv_stride) + size_t(hk * D);

#if HAS_MASK
    const bool my_k_ok = in_bounds && (tid < uint(BK)) && (valid_mask[batch_base + size_t(safe_j0) + tid] != 0);
    const uint k_bits = uint(simd_vote::vote_t(simd_ballot(my_k_ok)));
    const bool active_kv = in_bounds && (k_bits != 0u);
    if (in_bounds && !active_kv) {
        for (int idx = int(tid); idx < BK * D; idx += 32) {
            int r = idx / D;
            int d = idx % D;
            dk_out[kv_offset + size_t(r) * size_t(kv_stride) + size_t(d)] = bfloat(0.0f);
        }
    }
    const uint any_sg_active = simd_sum(active_kv ? 1u : 0u);
    threadgroup uint tg_active[SG];
    if (tid == 0) tg_active[sg] = any_sg_active;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tg_active[0] | tg_active[1] | tg_active[2] | tg_active[3]) == 0u) return;
#else
    const bool active_kv = in_bounds;
#endif

    auto K_tile = tensor(const_cast<device bfloat*>(k + kv_offset),
                         dextents<int, 2>{D, BK}, array<int, 2>{1, kv_stride});
    auto V_tile = tensor(const_cast<device bfloat*>(v + kv_offset),
                         dextents<int, 2>{D, BK}, array<int, 2>{1, kv_stride});

    constexpr auto kq_desc = matmul2d_descriptor(BK, BQ32, D, false, true, false);
    constexpr auto dkv_desc = matmul2d_descriptor(
        BK, D, BQ32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<kq_desc, execution_simdgroup> kq_op;
    matmul2d<dkv_desc, execution_simdgroup> dkv_op;

    using QTensorT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    auto scores_t = kq_op.template get_destination_cooperative_tensor<decltype(K_tile), QTensorT, float>();
    auto dp_t = kq_op.template get_destination_cooperative_tensor<decltype(V_tile), QTensorT, float>();
    auto ds_t = kq_op.template get_destination_cooperative_tensor<decltype(V_tile), QTensorT, bfloat>();
    auto acc_dk = dkv_op.template get_destination_cooperative_tensor<decltype(K_tile), QTensorT, float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < acc_dk.get_capacity(); ++i) acc_dk[i] = 0.0f;

    auto k_reg = kq_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    if (active_kv) k_reg.load(K_tile.slice<D, BK>(0, 0));
    auto vt = V_tile.slice<D, BK>(0, 0);

    threadgroup float q_stats[2][BQ32];
#if HAS_MASK
    threadgroup uint q_bits_tg;
#endif

    for (int sub = 0; sub < 4; ++sub) {
        const int hq = hk * 4 + sub;
        const size_t q_base = batch_base * size_t(q_stride) + size_t(hq * D);
        const size_t stat_base = size_t(b * hq_count + hq) * size_t(length);
        auto Q_all = tensor(const_cast<device bfloat*>(q + q_base),
                            dextents<int, 2>{D, length}, array<int, 2>{1, q_stride});
        auto dO_all = tensor(const_cast<device bfloat*>(do_buf + q_base),
                             dextents<int, 2>{D, length}, array<int, 2>{1, q_stride});

        #pragma clang loop unroll(disable)
        for (int i0 = 0; i0 < length; i0 += BQ32) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
#if HAS_MASK
                const bool my_q_ok = (valid_mask[batch_base + size_t(i0) + tid] != 0);
                const uint qb = uint(simd_vote::vote_t(simd_ballot(my_q_ok)));
                if (tid == 0) q_bits_tg = qb;
#endif
                q_stats[0][tid] = lse[stat_base + size_t(i0) + tid];
            }
            if (sg == 1) {
                q_stats[1][tid] = delta[stat_base + size_t(i0) + tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if HAS_MASK
            const uint q_bits = q_bits_tg;
            if (q_bits == 0u) continue;
#endif
            if (active_kv) {
                auto qt = Q_all.slice<D, BQ32>(0, i0);
                auto dot = dO_all.slice<D, BQ32>(0, i0);
                kq_op.run(k_reg, qt, scores_t);
                kq_op.run(vt, dot, dp_t);

                #pragma clang loop unroll(full)
                for (int c = 0; c < scores_t.get_capacity(); ++c) {
                    auto coord = scores_t.get_multidimensional_index(c); // [0]=q_col, [1]=k_row
                    int q_c = int(coord[0]);
#if HAS_MASK
                    int k_r = int(coord[1]);
                    bool v_ok = (((q_bits >> uint(q_c)) & (k_bits >> uint(k_r))) & 1u) != 0u;
                    float lse_q = q_stats[0][q_c];
                    float p = (v_ok && lse_q > -INFINITY) ? exp2(scores_t[c] * LOG2_SCALE - lse_q) : 0.0f;
#else
                    float lse_q = q_stats[0][q_c];
                    float p = (lse_q > -INFINITY) ? exp2(scores_t[c] * LOG2_SCALE - lse_q) : 0.0f;
#endif
                    ds_t[c] = bfloat(p * (dp_t[c] - q_stats[1][q_c]) * INV_SQRT_D);
                }

                auto ds_in = dkv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(ds_t);
                dkv_op.run(ds_in, qt, acc_dk);
            }
        }
    }

    if (active_kv) {
        auto dk_bf = dkv_op.template get_destination_cooperative_tensor<decltype(K_tile), QTensorT, bfloat>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < acc_dk.get_capacity(); ++i) {
#if HAS_MASK
            int k_r = int(acc_dk.get_multidimensional_index(i)[1]);
            bool k_ok = ((k_bits >> uint(k_r)) & 1u) != 0u;
            dk_bf[i] = k_ok ? bfloat(acc_dk[i]) : bfloat(0.0f);
#else
            dk_bf[i] = bfloat(acc_dk[i]);
#endif
        }
        auto dK_dst = tensor(dk_out + kv_offset, dextents<int, 2>{D, BK}, array<int, 2>{1, kv_stride});
        dk_bf.store(dK_dst);
    }
}

// -----------------------------------------------------------------------------
// 4. Backward Pass B (Q-stationary, Q cached in registers, dO streamed from L1):
//    Grid: (128 * (L_pad / 16), HK, B), Threadgroup: (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void flash_gqa_bwd_dq(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* do_buf [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device const uchar* valid_mask [[buffer(6)]],
    device bfloat* dq_out [[buffer(7)]],
    constant int& length [[buffer(8)]],
    constant int& hk_count [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_simdgroup]]
) {
    const int hq_count = hk_count * 4;
    const int q_stride = hq_count * D;
    const int kv_stride = hk_count * D;

    const int i0 = int(gid.x) * BQ;
    const int hk = int(gid.y);
    const int hq = hk * 4 + int(sg);
    const int b = int(gid.z);
    if (i0 >= length) return;

    const size_t batch_base = size_t(b) * size_t(length);
    const size_t q_offset = (batch_base + size_t(i0)) * size_t(q_stride) + size_t(hq * D);
    const size_t kv_base = batch_base * size_t(kv_stride) + size_t(hk * D);
    const size_t stat_base = size_t(b * hq_count + hq) * size_t(length) + size_t(i0);

#if HAS_MASK
    const bool my_q_ok = (tid < uint(BQ)) && (valid_mask[batch_base + size_t(i0) + tid] != 0);
    const uint q_bits = uint(simd_vote::vote_t(simd_ballot(my_q_ok)));
    if (q_bits == 0u) {
        for (int idx = int(tid); idx < BQ * D; idx += 32) {
            int r = idx / D;
            int d = idx % D;
            dq_out[q_offset + size_t(r) * size_t(q_stride) + size_t(d)] = bfloat(0.0f);
        }
        return;
    }
#endif

    threadgroup float q_stats[SG][2][BQ];
    if (tid < uint(BQ)) {
        q_stats[sg][0][tid] = lse[stat_base + tid];
        q_stats[sg][1][tid] = delta[stat_base + tid];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    auto Q_tile = tensor(const_cast<device bfloat*>(q + q_offset),
                         dextents<int, 2>{D, BQ}, array<int, 2>{1, q_stride});
    auto dO_tile = tensor(const_cast<device bfloat*>(do_buf + q_offset),
                          dextents<int, 2>{D, BQ}, array<int, 2>{1, q_stride});
    auto K_all = tensor(const_cast<device bfloat*>(k + kv_base),
                        dextents<int, 2>{D, length}, array<int, 2>{1, kv_stride});
    auto V_all = tensor(const_cast<device bfloat*>(v + kv_base),
                        dextents<int, 2>{D, length}, array<int, 2>{1, kv_stride});

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, D, false, true, false);
    constexpr auto dq_desc = matmul2d_descriptor(
        BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<dq_desc, execution_simdgroup> dq_op;

    auto scores = qk_op.template get_destination_cooperative_tensor<decltype(Q_tile), decltype(K_all), float>();
    auto dp = qk_op.template get_destination_cooperative_tensor<decltype(dO_tile), decltype(V_all), float>();
    auto ds_bf = qk_op.template get_destination_cooperative_tensor<decltype(Q_tile), decltype(K_all), bfloat>();
    auto acc_dq = dq_op.template get_destination_cooperative_tensor<decltype(Q_tile), decltype(K_all), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < acc_dq.get_capacity(); ++i) acc_dq[i] = 0.0f;

    auto qt = Q_tile.slice<D, BQ>(0, 0);
    auto dot = dO_tile.slice<D, BQ>(0, 0);
    auto q_reg = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    q_reg.load(qt);

    #pragma clang loop unroll(disable)
    for (int j0 = 0; j0 < length; j0 += BK) {
#if HAS_MASK
        const bool my_k_ok = (tid < uint(BK)) && (valid_mask[batch_base + size_t(j0) + tid] != 0);
        const uint k_bits = uint(simd_vote::vote_t(simd_ballot(my_k_ok)));
        if (k_bits == 0u) continue;
#endif
        auto kt = K_all.slice<D, BK>(0, j0);
        auto vt = V_all.slice<D, BK>(0, j0);
        qk_op.run(q_reg, kt, scores);
        qk_op.run(dot, vt, dp);

        #pragma clang loop unroll(full)
        for (int c = 0; c < scores.get_capacity(); ++c) {
            auto coord = scores.get_multidimensional_index(c); // [0]=k_col, [1]=q_row
            int q_r = int(coord[1]);
            float lse_q = q_stats[sg][0][q_r];
#if HAS_MASK
            int k_c = int(coord[0]);
            bool v_ok = (((q_bits >> uint(q_r)) & (k_bits >> uint(k_c))) & 1u) != 0u;
            float p = (v_ok && lse_q > -INFINITY) ? exp2(scores[c] * LOG2_SCALE - lse_q) : 0.0f;
#else
            float p = (lse_q > -INFINITY) ? exp2(scores[c] * LOG2_SCALE - lse_q) : 0.0f;
#endif
            ds_bf[c] = bfloat(p * (dp[c] - q_stats[sg][1][q_r]) * INV_SQRT_D);
        }

        auto ds_in = dq_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(ds_bf);
        dq_op.run(ds_in, kt, acc_dq);
    }

    auto dq_bf = dq_op.template get_destination_cooperative_tensor<decltype(Q_tile), decltype(K_all), bfloat>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc_dq.get_capacity(); ++i) {
#if HAS_MASK
        int q_r = int(acc_dq.get_multidimensional_index(i)[1]);
        bool q_ok = ((q_bits >> uint(q_r)) & 1u) != 0u;
        dq_bf[i] = q_ok ? bfloat(acc_dq[i]) : bfloat(0.0f);
#else
        dq_bf[i] = bfloat(acc_dq[i]);
#endif
    }
    auto dQ_dst = tensor(dq_out + q_offset, dextents<int, 2>{D, BQ}, array<int, 2>{1, q_stride});
    dq_bf.store(dQ_dst);
}

// -----------------------------------------------------------------------------
// 5. Fused Orthogonal RoPE Forward & Inverse-Transpose Backward on BLHD Q & K
//    Saves ONLY freqs (2.1 MiB shared across all 28 blocks; zero Q/K copies saved).
// -----------------------------------------------------------------------------
kernel void rope_qk_blhd(
    device const bfloat* q_in [[buffer(0)]],
    device const bfloat* k_in [[buffer(1)]],
    device const float4* freqs [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_out [[buffer(4)]],
    constant int& total_tokens [[buffer(5)]],
    constant int& hq [[buffer(6)]],
    constant int& hk [[buffer(7)]],
    constant int& inv [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const int pair = int(gid.x);
    if (pair >= 64) return;
    const int total_heads = hq + hk;
    const int tok = int(gid.y) / total_heads;
    const int h = int(gid.y) % total_heads;
    if (tok >= total_tokens) return;

    const float4 f = freqs[tok * 64 + pair];
    if (h < hq) {
        const size_t idx = (size_t(tok) * size_t(hq) + size_t(h)) * 128 + size_t(pair * 2);
        const float x0 = float(q_in[idx]);
        const float x1 = float(q_in[idx + 1]);
        if (inv == 0) {
            q_out[idx]     = bfloat((f.x * x0) + (f.y * x1));
            q_out[idx + 1] = bfloat((f.z * x0) + (f.w * x1));
        } else {
            q_out[idx]     = bfloat((f.x * x0) + (f.z * x1));
            q_out[idx + 1] = bfloat((f.y * x0) + (f.w * x1));
        }
    } else {
        const int kh = h - hq;
        const size_t idx = (size_t(tok) * size_t(hk) + size_t(kh)) * 128 + size_t(pair * 2);
        const float x0 = float(k_in[idx]);
        const float x1 = float(k_in[idx + 1]);
        if (inv == 0) {
            k_out[idx]     = bfloat((f.x * x0) + (f.y * x1));
            k_out[idx + 1] = bfloat((f.z * x0) + (f.w * x1));
        } else {
            k_out[idx]     = bfloat((f.x * x0) + (f.z * x1));
            k_out[idx + 1] = bfloat((f.y * x0) + (f.w * x1));
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Fused SwiGLU Forward & Backward (eliminates 130 MiB/block silu(gate) save)
// -----------------------------------------------------------------------------
kernel void swiglu_fwd_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= n) return;
    float g = float(gate[idx]);
    float silu_bf = float(bfloat(g / (1.0f + exp(-g))));
    out[idx] = bfloat(silu_bf * float(up[idx]));
}

kernel void swiglu_bwd_bf16(
    device const bfloat* dout [[buffer(0)]],
    device const bfloat* gate [[buffer(1)]],
    device const bfloat* up [[buffer(2)]],
    device bfloat* dgate [[buffer(3)]],
    device bfloat* dup [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= n) return;
    float dy = float(dout[idx]);
    float g = float(gate[idx]);
    float u = float(up[idx]);
    float sig = 1.0f / (1.0f + exp(-g));
    float silu_bf = float(bfloat(g * sig));
    dup[idx] = bfloat(dy * silu_bf);
    float dy_u = float(bfloat(dy * u));
    dgate[idx] = bfloat(dy_u * sig * (1.0f + g * (1.0f - sig)));
}

// -----------------------------------------------------------------------------
// 7. Fused Strided SwiGLU on Packed [Gate | Up] ([total_tokens, 2 * mlp_dim])
// -----------------------------------------------------------------------------
kernel void swiglu_gu_fwd_bf16(
    device const bfloat* gu [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant uint& total_elems [[buffer(2)]],
    constant uint& mlp_dim [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= total_elems) return;
    const size_t tok = size_t(idx / mlp_dim);
    const size_t d = size_t(idx % mlp_dim);
    const size_t gu_base = tok * size_t(2 * mlp_dim);
    const float g = float(gu[gu_base + d]);
    const float u = float(gu[gu_base + size_t(mlp_dim) + d]);
    const float silu_bf = float(bfloat(g / (1.0f + exp(-g))));
    out[idx] = bfloat(silu_bf * u);
}

kernel void swiglu_gu_bwd_bf16(
    device const bfloat* dout [[buffer(0)]],
    device const bfloat* gu [[buffer(1)]],
    device bfloat* dgu [[buffer(2)]],
    constant uint& total_elems [[buffer(3)]],
    constant uint& mlp_dim [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= total_elems) return;
    const size_t tok = size_t(idx / mlp_dim);
    const size_t d = size_t(idx % mlp_dim);
    const size_t gu_base = tok * size_t(2 * mlp_dim);
    const float dy = float(dout[idx]);
    const float g = float(gu[gu_base + d]);
    const float u = float(gu[gu_base + size_t(mlp_dim) + d]);
    const float sig = 1.0f / (1.0f + exp(-g));
    const float silu_bf = float(bfloat(g * sig));
    dgu[gu_base + size_t(mlp_dim) + d] = bfloat(dy * silu_bf);
    const float dy_u = float(bfloat(dy * u));
    dgu[gu_base + d] = bfloat(dy_u * sig * (1.0f + g * (1.0f - sig)));
}

// Emits transient down_in = silu(g) * u in the same pass as dgu so mlp.down never
// saves 130 MiB/block of activations across forward -> backward.
kernel void swiglu_gu_bwd_act_bf16(
    device const bfloat* dout [[buffer(0)]],
    device const bfloat* gu [[buffer(1)]],
    device bfloat* dgu [[buffer(2)]],
    device bfloat* act_out [[buffer(3)]],
    constant uint& total_elems [[buffer(4)]],
    constant uint& mlp_dim [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= total_elems) return;
    const size_t tok = size_t(idx / mlp_dim);
    const size_t d = size_t(idx % mlp_dim);
    const size_t gu_base = tok * size_t(2 * mlp_dim);
    const float dy = float(dout[idx]);
    const float g = float(gu[gu_base + d]);
    const float u = float(gu[gu_base + size_t(mlp_dim) + d]);
    const float sig = 1.0f / (1.0f + exp(-g));
    const float silu_bf = float(bfloat(g * sig));
    act_out[idx] = bfloat(silu_bf * u);
    dgu[gu_base + size_t(mlp_dim) + d] = bfloat(dy * silu_bf);
    const float dy_u = float(bfloat(dy * u));
    dgu[gu_base + d] = bfloat(dy_u * sig * (1.0f + g * (1.0f - sig)));
}

// -----------------------------------------------------------------------------
// 8. Fused BF16 RMSNorm (eliminates x.float() FP32 save & cast kernels)
//    Grid: (256 * num_rows, 1, 1), Threadgroup: (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void rmsnorm_fwd_bf16(
    device const bfloat* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    device float* rstd_out [[buffer(3)]],
    constant int& num_rows [[buffer(4)]],
    constant int& features [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (int(row) >= num_rows) return;
    const int tid = int(sg * 32 + lane);
    const size_t base = size_t(row) * size_t(features);

    float sum_sq = 0.0f;
    for (int d = tid; d < features; d += 256) {
        float v = float(x[base + size_t(d)]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float tg_sum[8];
    if (lane == 0) tg_sum[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float total = (lane < 8) ? tg_sum[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) {
            tg_sum[0] = rsqrt(total / float(features) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = tg_sum[0];
    if (tid == 0) rstd_out[row] = rstd;

    for (int d = tid; d < features; d += 256) {
        float v = float(x[base + size_t(d)]);
        out[base + size_t(d)] = bfloat(v * rstd * (scale[d] + 1.0f));
    }
}

kernel void rmsnorm_bwd_bf16(
    device const bfloat* dy [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const float* rstd_in [[buffer(3)]],
    device bfloat* dx [[buffer(4)]],
    constant int& num_rows [[buffer(5)]],
    constant int& features [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (int(row) >= num_rows) return;
    const int tid = int(sg * 32 + lane);
    const size_t base = size_t(row) * size_t(features);
    const float rstd = rstd_in[row];

    float dot = 0.0f;
    for (int d = tid; d < features; d += 256) {
        float xr = float(x[base + size_t(d)]) * rstd;
        float g = float(dy[base + size_t(d)]) * (scale[d] + 1.0f);
        dot = fma(g, xr, dot);
    }
    dot = simd_sum(dot);

    threadgroup float tg_sum[8];
    if (lane == 0) tg_sum[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float total = (lane < 8) ? tg_sum[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) {
            tg_sum[0] = total / float(features);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float c = tg_sum[0];

    for (int d = tid; d < features; d += 256) {
        float xr = float(x[base + size_t(d)]) * rstd;
        float g = float(dy[base + size_t(d)]) * (scale[d] + 1.0f);
        dx[base + size_t(d)] = bfloat(rstd * (g - xr * c));
    }
}

// -----------------------------------------------------------------------------
// 9. Fused BF16 RMSNorm + Modulation: out = (1 + mod_scale) * rmsnorm(x) + mod_shift
//    Eliminates BOTH x.float() (97.5 MiB) AND norm_out (48.75 MiB) saves per norm!
// -----------------------------------------------------------------------------
kernel void rmsnorm_mod_fwd_bf16(
    device const bfloat* x [[buffer(0)]],
    device const float* norm_scale [[buffer(1)]],
    device const bfloat* mod_scale [[buffer(2)]],
    device const bfloat* mod_shift [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    device float* rstd_out [[buffer(5)]],
    constant int& num_rows [[buffer(6)]],
    constant int& seq_len [[buffer(7)]],
    constant int& features [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (int(row) >= num_rows) return;
    const int tid = int(sg * 32 + lane);
    const int b = int(row) / seq_len;
    const size_t base = size_t(row) * size_t(features);
    const size_t mod_base = size_t(b) * size_t(features);

    float sum_sq = 0.0f;
    for (int d = tid; d < features; d += 256) {
        float v = float(x[base + size_t(d)]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float tg_sum[8];
    if (lane == 0) tg_sum[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float total = (lane < 8) ? tg_sum[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) {
            tg_sum[0] = rsqrt(total / float(features) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = tg_sum[0];
    if (tid == 0) rstd_out[row] = rstd;

    for (int d = tid; d < features; d += 256) {
        float norm_bf = float(bfloat(float(x[base + size_t(d)]) * rstd * (norm_scale[d] + 1.0f)));
        float s = float(bfloat(1.0f + float(mod_scale[mod_base + size_t(d)])));
        float prod_bf = float(bfloat(s * norm_bf));
        out[base + size_t(d)] = bfloat(prod_bf + float(mod_shift[mod_base + size_t(d)]));
    }
}

kernel void rmsnorm_mod_bwd_dx_bf16(
    device const bfloat* dh [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device const float* norm_scale [[buffer(2)]],
    device const bfloat* mod_scale [[buffer(3)]],
    device const float* rstd_in [[buffer(4)]],
    device bfloat* dx [[buffer(5)]],
    constant int& num_rows [[buffer(6)]],
    constant int& seq_len [[buffer(7)]],
    constant int& features [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (int(row) >= num_rows) return;
    const int tid = int(sg * 32 + lane);
    const int b = int(row) / seq_len;
    const size_t base = size_t(row) * size_t(features);
    const size_t mod_base = size_t(b) * size_t(features);
    const float rstd = rstd_in[row];

    float dot = 0.0f;
    for (int d = tid; d < features; d += 256) {
        float xr = float(x[base + size_t(d)]) * rstd;
        float s = float(bfloat(1.0f + float(mod_scale[mod_base + size_t(d)])));
        float dy_s = float(bfloat(float(dh[base + size_t(d)]) * s));
        float g = dy_s * (norm_scale[d] + 1.0f);
        dot = fma(g, xr, dot);
    }
    dot = simd_sum(dot);

    threadgroup float tg_sum[8];
    if (lane == 0) tg_sum[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float total = (lane < 8) ? tg_sum[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) {
            tg_sum[0] = total / float(features);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float c = tg_sum[0];

    for (int d = tid; d < features; d += 256) {
        float xr = float(x[base + size_t(d)]) * rstd;
        float s = float(bfloat(1.0f + float(mod_scale[mod_base + size_t(d)])));
        float dy_s = float(bfloat(float(dh[base + size_t(d)]) * s));
        float g = dy_s * (norm_scale[d] + 1.0f);
        dx[base + size_t(d)] = bfloat(rstd * (g - xr * c));
    }
}

kernel void rmsnorm_mod_bwd_dmod_bf16(
    device const bfloat* dh [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device const float* norm_scale [[buffer(2)]],
    device const float* rstd_in [[buffer(3)]],
    device bfloat* d_mod_scale [[buffer(4)]],
    device bfloat* d_mod_shift [[buffer(5)]],
    constant int& seq_len [[buffer(6)]],
    constant int& features [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    const int d = int(gid.x);
    const int tx = int(lid.x);
    const int ty = int(lid.y);
    const int b = int(gid.z);

    float sum_ds = 0.0f;
    float sum_db = 0.0f;
    if (d < features) {
        const float w = norm_scale[d] + 1.0f;
        const size_t b_row_base = size_t(b) * size_t(seq_len);
        for (int l = ty; l < seq_len; l += 8) {
            const size_t row = b_row_base + size_t(l);
            const size_t idx = row * size_t(features) + size_t(d);
            const float dy = float(dh[idx]);
            const float norm_bf = float(bfloat(float(x[idx]) * rstd_in[row] * w));
            sum_db += dy;
            sum_ds = fma(dy, norm_bf, sum_ds);
        }
    }

    threadgroup float smem_ds[8][32];
    threadgroup float smem_db[8][32];
    smem_ds[ty][tx] = sum_ds;
    smem_db[ty][tx] = sum_db;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0 && d < features) {
        float acc_s = 0.0f;
        float acc_b = 0.0f;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            acc_s += smem_ds[k][tx];
            acc_b += smem_db[k][tx];
        }
        const size_t out_idx = size_t(b) * size_t(features) + size_t(d);
        d_mod_scale[out_idx] = bfloat(acc_s);
        d_mod_shift[out_idx] = bfloat(acc_b);
    }
}

// -----------------------------------------------------------------------------
// 10. Fused QKNorm + Orthogonal RoPE + V Unpack/Pack directly on Packed QKVG
//     qkvg layout: [total_tokens, qkvg_stride] BF16 where qkvg_stride = (2*hq + 2*hk)*128
//       [0 .. hq*128):                  Q
//       [hq*128 .. (hq+hk)*128):        K
//       [(hq+hk)*128 .. (hq+2*hk)*128): V
//       [(hq+2*hk)*128 .. qkvg_stride): Gate
//     Grid: (32, total_tokens * (hq + 2*hk), 1), Threadgroup: (32, 4, 1)
// -----------------------------------------------------------------------------
kernel void qknorm_rope_from_qkvg_fwd(
    device const bfloat* qkvg [[buffer(0)]],
    device const float* q_scale [[buffer(1)]],
    device const float* k_scale [[buffer(2)]],
    device const float4* freqs [[buffer(3)]],
    device bfloat* q_out [[buffer(4)]],
    device bfloat* k_out [[buffer(5)]],
    device bfloat* v_out [[buffer(6)]],
    device float* qk_rstd [[buffer(7)]],
    constant int& total_tokens [[buffer(8)]],
    constant int& hq [[buffer(9)]],
    constant int& hk [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const int total_h = hq + 2 * hk;
    const int row_head = int(gid.y);
    if (row_head >= total_tokens * total_h) return;

    const int tok = row_head / total_h;
    const int h_all = row_head % total_h;
    const int qkvg_stride = (2 * hq + 2 * hk) * 128;
    const size_t src_base = size_t(tok) * size_t(qkvg_stride) + size_t(h_all * 128);

    const int p0 = int(lane);
    const int p1 = int(lane) + 32;
    const int d0 = p0 * 2;
    const int d1 = p1 * 2;

    if (h_all >= hq + hk) {
        const int vh = h_all - (hq + hk);
        const size_t dst_base = (size_t(tok) * size_t(hk) + size_t(vh)) * 128;
        v_out[dst_base + d0]     = qkvg[src_base + d0];
        v_out[dst_base + d0 + 1] = qkvg[src_base + d0 + 1];
        v_out[dst_base + d1]     = qkvg[src_base + d1];
        v_out[dst_base + d1 + 1] = qkvg[src_base + d1 + 1];
        return;
    }

    const float u0 = float(qkvg[src_base + d0]);
    const float u1 = float(qkvg[src_base + d0 + 1]);
    const float u2 = float(qkvg[src_base + d1]);
    const float u3 = float(qkvg[src_base + d1 + 1]);

    const float sum_sq = simd_sum(u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3);
    const float rstd = rsqrt(sum_sq * (1.0f / 128.0f) + eps);
    if (lane == 0) {
        qk_rstd[size_t(tok) * size_t(hq + hk) + size_t(h_all)] = rstd;
    }

    device const float* nscale = (h_all < hq) ? q_scale : k_scale;
    const float n0 = float(bfloat(u0 * rstd * (nscale[d0] + 1.0f)));
    const float n1 = float(bfloat(u1 * rstd * (nscale[d0 + 1] + 1.0f)));
    const float n2 = float(bfloat(u2 * rstd * (nscale[d1] + 1.0f)));
    const float n3 = float(bfloat(u3 * rstd * (nscale[d1 + 1] + 1.0f)));

    const float4 f0 = freqs[size_t(tok) * 64 + size_t(p0)];
    const float4 f1 = freqs[size_t(tok) * 64 + size_t(p1)];

    device bfloat* dst = (h_all < hq)
        ? (q_out + (size_t(tok) * size_t(hq) + size_t(h_all)) * 128)
        : (k_out + (size_t(tok) * size_t(hk) + size_t(h_all - hq)) * 128);

    dst[d0]     = bfloat((f0.x * n0) + (f0.y * n1));
    dst[d0 + 1] = bfloat((f0.z * n0) + (f0.w * n1));
    dst[d1]     = bfloat((f1.x * n2) + (f1.y * n3));
    dst[d1 + 1] = bfloat((f1.z * n2) + (f1.w * n3));
}

kernel void qknorm_rope_to_qkvg_bwd(
    device const bfloat* dq_in [[buffer(0)]],
    device const bfloat* dk_in [[buffer(1)]],
    device const bfloat* dv_in [[buffer(2)]],
    device const bfloat* qkvg [[buffer(3)]],
    device const float* q_scale [[buffer(4)]],
    device const float* k_scale [[buffer(5)]],
    device const float4* freqs [[buffer(6)]],
    device const float* qk_rstd [[buffer(7)]],
    device bfloat* d_qkvg [[buffer(8)]],
    constant int& total_tokens [[buffer(9)]],
    constant int& hq [[buffer(10)]],
    constant int& hk [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const int total_h = hq + 2 * hk;
    const int row_head = int(gid.y);
    if (row_head >= total_tokens * total_h) return;

    const int tok = row_head / total_h;
    const int h_all = row_head % total_h;
    const int qkvg_stride = (2 * hq + 2 * hk) * 128;
    const size_t qkvg_base = size_t(tok) * size_t(qkvg_stride) + size_t(h_all * 128);

    const int p0 = int(lane);
    const int p1 = int(lane) + 32;
    const int d0 = p0 * 2;
    const int d1 = p1 * 2;

    if (h_all >= hq + hk) {
        const int vh = h_all - (hq + hk);
        const size_t v_base = (size_t(tok) * size_t(hk) + size_t(vh)) * 128;
        d_qkvg[qkvg_base + d0]     = dv_in[v_base + d0];
        d_qkvg[qkvg_base + d0 + 1] = dv_in[v_base + d0 + 1];
        d_qkvg[qkvg_base + d1]     = dv_in[v_base + d1];
        d_qkvg[qkvg_base + d1 + 1] = dv_in[v_base + d1 + 1];
        return;
    }

    device const bfloat* d_rot = (h_all < hq)
        ? (dq_in + (size_t(tok) * size_t(hq) + size_t(h_all)) * 128)
        : (dk_in + (size_t(tok) * size_t(hk) + size_t(h_all - hq)) * 128);

    const float dy0 = float(d_rot[d0]);
    const float dy1 = float(d_rot[d0 + 1]);
    const float dy2 = float(d_rot[d1]);
    const float dy3 = float(d_rot[d1 + 1]);

    const float4 f0 = freqs[size_t(tok) * 64 + size_t(p0)];
    const float4 f1 = freqs[size_t(tok) * 64 + size_t(p1)];

    const float dn0 = float(bfloat((f0.x * dy0) + (f0.z * dy1)));
    const float dn1 = float(bfloat((f0.y * dy0) + (f0.w * dy1)));
    const float dn2 = float(bfloat((f1.x * dy2) + (f1.z * dy3)));
    const float dn3 = float(bfloat((f1.y * dy2) + (f1.w * dy3)));

    const float u0 = float(qkvg[qkvg_base + d0]);
    const float u1 = float(qkvg[qkvg_base + d0 + 1]);
    const float u2 = float(qkvg[qkvg_base + d1]);
    const float u3 = float(qkvg[qkvg_base + d1 + 1]);
    const float rstd = qk_rstd[size_t(tok) * size_t(hq + hk) + size_t(h_all)];

    device const float* nscale = (h_all < hq) ? q_scale : k_scale;
    const float g0 = dn0 * (nscale[d0] + 1.0f);
    const float g1 = dn1 * (nscale[d0 + 1] + 1.0f);
    const float g2 = dn2 * (nscale[d1] + 1.0f);
    const float g3 = dn3 * (nscale[d1 + 1] + 1.0f);

    const float xr0 = u0 * rstd;
    const float xr1 = u1 * rstd;
    const float xr2 = u2 * rstd;
    const float xr3 = u3 * rstd;

    const float c = simd_sum(g0 * xr0 + g1 * xr1 + g2 * xr2 + g3 * xr3) * (1.0f / 128.0f);

    d_qkvg[qkvg_base + d0]     = bfloat(rstd * (g0 - xr0 * c));
    d_qkvg[qkvg_base + d0 + 1] = bfloat(rstd * (g1 - xr1 * c));
    d_qkvg[qkvg_base + d1]     = bfloat(rstd * (g2 - xr2 * c));
    d_qkvg[qkvg_base + d1 + 1] = bfloat(rstd * (g3 - xr3 * c));
}

// -----------------------------------------------------------------------------
// 11. Fused Attention Output Gating reading/writing Gate directly in Packed QKVG
//     wo_in = attn_out * sigmoid(qkvg[:, gate_offset : gate_offset + q_dim])
// -----------------------------------------------------------------------------
kernel void attn_gate_from_qkvg_fwd(
    device const bfloat* attn_out [[buffer(0)]],
    device const bfloat* qkvg [[buffer(1)]],
    device bfloat* wo_in [[buffer(2)]],
    constant uint& total_elems [[buffer(3)]],
    constant uint& q_dim [[buffer(4)]],
    constant uint& qkvg_stride [[buffer(5)]],
    constant uint& gate_offset [[buffer(6)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= total_elems) return;
    const size_t tok = size_t(idx / q_dim);
    const size_t d = size_t(idx % q_dim);
    const float a = float(attn_out[idx]);
    const float g = float(qkvg[tok * size_t(qkvg_stride) + size_t(gate_offset) + d]);
    const float sig_bf = float(bfloat(1.0f / (1.0f + exp(-g))));
    wo_in[idx] = bfloat(a * sig_bf);
}

kernel void attn_gate_from_qkvg_bwd(
    device const bfloat* d_wo_in [[buffer(0)]],
    device const bfloat* attn_out [[buffer(1)]],
    device const bfloat* qkvg [[buffer(2)]],
    device bfloat* d_attn_out [[buffer(3)]],
    device bfloat* d_qkvg [[buffer(4)]],
    constant uint& total_elems [[buffer(5)]],
    constant uint& q_dim [[buffer(6)]],
    constant uint& qkvg_stride [[buffer(7)]],
    constant uint& gate_offset [[buffer(8)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= total_elems) return;
    const size_t tok = size_t(idx / q_dim);
    const size_t d = size_t(idx % q_dim);
    const size_t g_idx = tok * size_t(qkvg_stride) + size_t(gate_offset) + d;
    const float dy = float(d_wo_in[idx]);
    const float a = float(attn_out[idx]);
    const float g = float(qkvg[g_idx]);
    const float sig = 1.0f / (1.0f + exp(-g));
    const float sig_bf = float(bfloat(sig));
    d_attn_out[idx] = bfloat(dy * sig_bf);
    const float dy_a = float(bfloat(dy * a));
    d_qkvg[g_idx] = bfloat(dy_a * sig * (1.0f - sig));
}

// Emits transient wo_in = attn_out * sigmoid(gate) in the same pass as d_attn_out & d_gate
// so attn.wo never saves 48.75 MiB/block of activations across forward -> backward.
kernel void attn_gate_from_qkvg_bwd_act(
    device const bfloat* d_wo_in [[buffer(0)]],
    device const bfloat* attn_out [[buffer(1)]],
    device const bfloat* qkvg [[buffer(2)]],
    device bfloat* d_attn_out [[buffer(3)]],
    device bfloat* d_qkvg [[buffer(4)]],
    device bfloat* wo_in_out [[buffer(5)]],
    constant uint& total_elems [[buffer(6)]],
    constant uint& q_dim [[buffer(7)]],
    constant uint& qkvg_stride [[buffer(8)]],
    constant uint& gate_offset [[buffer(9)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= total_elems) return;
    const size_t tok = size_t(idx / q_dim);
    const size_t d = size_t(idx % q_dim);
    const size_t g_idx = tok * size_t(qkvg_stride) + size_t(gate_offset) + d;
    const float dy = float(d_wo_in[idx]);
    const float a = float(attn_out[idx]);
    const float g = float(qkvg[g_idx]);
    const float sig = 1.0f / (1.0f + exp(-g));
    const float sig_bf = float(bfloat(sig));
    wo_in_out[idx] = bfloat(a * sig_bf);
    d_attn_out[idx] = bfloat(dy * sig_bf);
    const float dy_a = float(bfloat(dy * a));
    d_qkvg[g_idx] = bfloat(dy_a * sig * (1.0f - sig));
}

// -----------------------------------------------------------------------------
// 12. Fused Gated Residual: out = x + gate * branch
//     x, branch, out: [B, L, D] BF16 contiguous (total_elems = B * L * D)
//     gate:           [B, 1, D] BF16 contiguous
//     Eliminates intermediate (gate * branch) [B, L, D] allocation in forward
//     and makes dx = dy a zero-copy passthrough in backward.
// -----------------------------------------------------------------------------
kernel void gated_residual_fwd_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* branch [[buffer(1)]],
    device const bfloat* gate [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& features [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x * 4;
    const uint row = gid.y;
    if (row >= num_rows || d >= features) return;
    const uint b = (num_rows == seq_len) ? 0u : (row / seq_len);
    const size_t base = size_t(row) * size_t(features) + size_t(d);
    const size_t g_base = size_t(b) * size_t(features) + size_t(d);
    if (d + 4 <= features) {
        bfloat4 xv = *reinterpret_cast<device const bfloat4*>(x + base);
        bfloat4 bv = *reinterpret_cast<device const bfloat4*>(branch + base);
        bfloat4 gv = *reinterpret_cast<device const bfloat4*>(gate + g_base);
        bfloat4 ov;
        ov.x = bfloat(float(xv.x) + float(bfloat(float(gv.x) * float(bv.x))));
        ov.y = bfloat(float(xv.y) + float(bfloat(float(gv.y) * float(bv.y))));
        ov.z = bfloat(float(xv.z) + float(bfloat(float(gv.z) * float(bv.z))));
        ov.w = bfloat(float(xv.w) + float(bfloat(float(gv.w) * float(bv.w))));
        *reinterpret_cast<device bfloat4*>(out + base) = ov;
    } else {
        for (uint k = 0; k < 4 && d + k < features; ++k) {
            float prod = float(bfloat(float(gate[g_base + k]) * float(branch[base + k])));
            out[base + k] = bfloat(float(x[base + k]) + prod);
        }
    }
}

kernel void gated_residual_bwd_dbranch_bf16(
    device const bfloat* dy [[buffer(0)]],
    device const bfloat* gate [[buffer(1)]],
    device bfloat* d_branch [[buffer(2)]],
    constant uint& num_rows [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& features [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x * 4;
    const uint row = gid.y;
    if (row >= num_rows || d >= features) return;
    const uint b = (num_rows == seq_len) ? 0u : (row / seq_len);
    const size_t base = size_t(row) * size_t(features) + size_t(d);
    const size_t g_base = size_t(b) * size_t(features) + size_t(d);
    if (d + 4 <= features) {
        bfloat4 dyv = *reinterpret_cast<device const bfloat4*>(dy + base);
        bfloat4 gv = *reinterpret_cast<device const bfloat4*>(gate + g_base);
        bfloat4 dbv;
        dbv.x = bfloat(float(dyv.x) * float(gv.x));
        dbv.y = bfloat(float(dyv.y) * float(gv.y));
        dbv.z = bfloat(float(dyv.z) * float(gv.z));
        dbv.w = bfloat(float(dyv.w) * float(gv.w));
        *reinterpret_cast<device bfloat4*>(d_branch + base) = dbv;
    } else {
        for (uint k = 0; k < 4 && d + k < features; ++k) {
            d_branch[base + k] = bfloat(float(dy[base + k]) * float(gate[g_base + k]));
        }
    }
}

kernel void gated_residual_bwd_dgate_bf16(
    device const bfloat* dy [[buffer(0)]],
    device const bfloat* branch [[buffer(1)]],
    device bfloat* d_gate [[buffer(2)]],
    constant int& seq_len [[buffer(3)]],
    constant int& features [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    const int d = int(gid.x);
    const int tx = int(lid.x);
    const int ty = int(lid.y);
    const int b = int(gid.z);

    float sum_dg = 0.0f;
    if (d < features) {
        const size_t b_row_base = size_t(b) * size_t(seq_len);
        for (int l = ty; l < seq_len; l += 8) {
            const size_t idx = (b_row_base + size_t(l)) * size_t(features) + size_t(d);
            sum_dg = fma(float(dy[idx]), float(branch[idx]), sum_dg);
        }
    }

    threadgroup float smem_dg[8][32];
    smem_dg[ty][tx] = sum_dg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0 && d < features) {
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            acc += smem_dg[k][tx];
        }
        d_gate[size_t(b) * size_t(features) + size_t(d)] = bfloat(acc);
    }
}

// -----------------------------------------------------------------------------
// 13. M5 MPP INT8 Frozen-Base TensorOps (W8A8 136+ TOPS & W8A16 94 TFLOPS Mixed)
//     Single [N, K] int8_t weight copy (-11.9 GiB RAM across 28 Krea 2 blocks)
//     used for BOTH forward (NT) and adjoint-exact backward (NN / scratch NT).
// -----------------------------------------------------------------------------
kernel void quant_bf16_to_i8_rowwise(
    device const bfloat* X [[buffer(0)]],
    device int8_t* X_q [[buffer(1)]],
    device float* scale_out [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= M) return;
    device const bfloat* xr = X + (ulong)row * K;
    float vmax = 0.0f;
    uint k_vec_end = (K >> 2) << 2;
    for (uint col = tid * 4; col < k_vec_end; col += 256 * 4) {
        bfloat4 v = *reinterpret_cast<device const bfloat4*>(xr + col);
        vmax = fmax(vmax, fmax(fabs(float(v.x)), fabs(float(v.y))));
        vmax = fmax(vmax, fmax(fabs(float(v.z)), fabs(float(v.w))));
    }
    for (uint col = k_vec_end + tid; col < K; col += 256) {
        vmax = fmax(vmax, fabs(float(xr[col])));
    }
    vmax = simd_max(vmax);
    threadgroup float sg_max[8];
    if (lane == 0) sg_max[sg_id] = vmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float m = (lane < 8) ? sg_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0) {
            float sc = fmax(m, 1e-12f) * (1.0f / 127.0f);
            sg_max[0] = sc;
            scale_out[row] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = 1.0f / sg_max[0];
    device int8_t* xq = X_q + (ulong)row * K;
    for (uint col = tid * 4; col < k_vec_end; col += 256 * 4) {
        bfloat4 v = *reinterpret_cast<device const bfloat4*>(xr + col);
        char4 q;
        q.x = int8_t(rint(clamp(float(v.x) * inv_sc, -127.0f, 127.0f)));
        q.y = int8_t(rint(clamp(float(v.y) * inv_sc, -127.0f, 127.0f)));
        q.z = int8_t(rint(clamp(float(v.z) * inv_sc, -127.0f, 127.0f)));
        q.w = int8_t(rint(clamp(float(v.w) * inv_sc, -127.0f, 127.0f)));
        *reinterpret_cast<device char4*>(xq + col) = q;
    }
    for (uint col = k_vec_end + tid; col < K; col += 256) {
        xq[col] = int8_t(rint(clamp(float(xr[col]) * inv_sc, -127.0f, 127.0f)));
    }
}

kernel void quant_bf16_colscaled_to_i8_rowwise(
    device const bfloat* dY [[buffer(0)]],
    device const float* col_scale [[buffer(1)]],
    device int8_t* dY_q [[buffer(2)]],
    device float* scale_out [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= M) return;
    device const bfloat* yr = dY + (ulong)row * N;
    float vmax = 0.0f;
    uint n_vec_end = (N >> 2) << 2;
    for (uint col = tid * 4; col < n_vec_end; col += 256 * 4) {
        bfloat4 v = *reinterpret_cast<device const bfloat4*>(yr + col);
        float4 cs = *reinterpret_cast<device const float4*>(col_scale + col);
        vmax = fmax(vmax, fmax(fabs(float(v.x) * cs.x), fabs(float(v.y) * cs.y)));
        vmax = fmax(vmax, fmax(fabs(float(v.z) * cs.z), fabs(float(v.w) * cs.w)));
    }
    for (uint col = n_vec_end + tid; col < N; col += 256) {
        vmax = fmax(vmax, fabs(float(yr[col]) * col_scale[col]));
    }
    vmax = simd_max(vmax);
    threadgroup float sg_max[8];
    if (lane == 0) sg_max[sg_id] = vmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float m = (lane < 8) ? sg_max[lane] : 0.0f;
        m = simd_max(m);
        if (lane == 0) {
            float sc = fmax(m, 1e-12f) * (1.0f / 127.0f);
            sg_max[0] = sc;
            scale_out[row] = sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = 1.0f / sg_max[0];
    device int8_t* yq = dY_q + (ulong)row * N;
    for (uint col = tid * 4; col < n_vec_end; col += 256 * 4) {
        bfloat4 v = *reinterpret_cast<device const bfloat4*>(yr + col);
        float4 cs = *reinterpret_cast<device const float4*>(col_scale + col);
        char4 q;
        q.x = int8_t(rint(clamp((float(v.x) * cs.x) * inv_sc, -127.0f, 127.0f)));
        q.y = int8_t(rint(clamp((float(v.y) * cs.y) * inv_sc, -127.0f, 127.0f)));
        q.z = int8_t(rint(clamp((float(v.z) * cs.z) * inv_sc, -127.0f, 127.0f)));
        q.w = int8_t(rint(clamp((float(v.w) * cs.w) * inv_sc, -127.0f, 127.0f)));
        *reinterpret_cast<device char4*>(yq + col) = q;
    }
    for (uint col = n_vec_end + tid; col < N; col += 256) {
        yq[col] = int8_t(rint(clamp((float(yr[col]) * col_scale[col]) * inv_sc, -127.0f, 127.0f)));
    }
}

kernel void gemm_i8_nt_bf16(
    device int8_t* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    device const float* scale_a [[buffer(2)]],
    device const float* scale_b [[buffer(3)]],
    device bfloat* Out [[buffer(4)]],
    constant uint& M [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& K [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    uint m0 = gid.y * BM;
    uint n0 = gid.x * BN;
    if (m0 >= M || n0 >= N) return;

    threadgroup float sa_s[BM];
    threadgroup float sb_s[BN];
    if (tid < BM) sa_s[tid] = (m0 + tid < M) ? scale_a[m0 + tid] : 0.0f;
    else if (tid < BM + BN) {
        uint j = tid - BM;
        sb_s[j] = (n0 + j < N) ? scale_b[n0 + j] : 0.0f;
    }

    auto tA = tensor<device int8_t, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(K, N));
    auto sA = tA.slice(0, (int)m0);
    auto sB = tB.slice(0, (int)n0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, -1, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), int>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(sA, sB, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m0 + BM <= M && n0 + BN <= N) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                uint lm = (uint)coord[1];
                uint ln = (uint)coord[0];
                Out[(ulong)(m0 + lm) * N + (n0 + ln)] = bfloat(float(cT[i]) * (sa_s[lm] * sb_s[ln]));
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                uint lm = (uint)coord[1];
                uint ln = (uint)coord[0];
                if (m0 + lm < M && n0 + ln < N) {
                    Out[(ulong)(m0 + lm) * N + (n0 + ln)] = bfloat(float(cT[i]) * (sa_s[lm] * sb_s[ln]));
                }
            }
        }
    }
}

kernel void gemm_i8_nn_bf16(
    device int8_t* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    device const float* scale_a [[buffer(2)]],
    device bfloat* Out [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64;
    constexpr int BK = 64;
    uint m0 = gid.y * BM;
    uint k0 = gid.x * BK;
    if (m0 >= M || k0 >= K) return;

    threadgroup float sa_s[BM];
    if (tid < BM) sa_s[tid] = (m0 + tid < M) ? scale_a[m0 + tid] : 0.0f;

    auto tA = tensor<device int8_t, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(N, M));
    auto tB = tensor<device int8_t, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(K, N));
    auto sA = tA.slice(0, (int)m0);
    auto sB = tB.slice((int)k0, 0);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, -1, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), int>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(sA, sB, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m0 + BM <= M && k0 + BK <= K) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                uint lm = (uint)coord[1];
                uint lk = (uint)coord[0];
                Out[(ulong)(m0 + lm) * K + (k0 + lk)] = bfloat(float(cT[i]) * sa_s[lm]);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                uint lm = (uint)coord[1];
                uint lk = (uint)coord[0];
                if (m0 + lm < M && k0 + lk < K) {
                    Out[(ulong)(m0 + lm) * K + (k0 + lk)] = bfloat(float(cT[i]) * sa_s[lm]);
                }
            }
        }
    }
}

kernel void transpose_i8_32x32(
    device const int8_t* src [[buffer(0)]],
    device int8_t* dst [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    threadgroup int8_t tile[32][33];
    uint x = gid.x * 32 + tid.x;
    uint y0 = gid.y * 32 + tid.y;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 32; j += 8) {
        uint y = y0 + j;
        if (x < cols && y < rows) tile[tid.y + j][tid.x] = src[(ulong)y * cols + x];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint dx = gid.y * 32 + tid.x;
    uint dy0 = gid.x * 32 + tid.y;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 32; j += 8) {
        uint dy = dy0 + j;
        if (dx < rows && dy < cols) dst[(ulong)dy * rows + dx] = tile[tid.x][tid.y + j];
    }
}

kernel void scale_cols_bf16(
    device const bfloat* dY [[buffer(0)]],
    device const float* sw [[buffer(1)]],
    device bfloat* dY_s [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint col = gid.x * 4;
    const uint row = gid.y;
    if (row >= M || col >= N) return;
    const size_t base = size_t(row) * size_t(N) + size_t(col);
    if (col + 4 <= N) {
        bfloat4 v = *reinterpret_cast<device const bfloat4*>(dY + base);
        float4 s = *reinterpret_cast<device const float4*>(sw + col);
        bfloat4 o;
        o.x = bfloat(float(v.x) * s.x);
        o.y = bfloat(float(v.y) * s.y);
        o.z = bfloat(float(v.z) * s.z);
        o.w = bfloat(float(v.w) * s.w);
        *reinterpret_cast<device bfloat4*>(dY_s + base) = o;
    } else {
        for (uint k = 0; k < 4 && col + k < N; ++k) {
            dY_s[base + k] = bfloat(float(dY[base + k]) * sw[col + k]);
        }
    }
}

kernel void gemm_bf16_x_i8_nt(
    device bfloat* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    device const float* scale_b [[buffer(2)]],
    device bfloat* Out [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& has_scale [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    uint m0 = gid.y * BM;
    uint n0 = gid.x * BN;
    if (m0 >= M || n0 >= N) return;
    threadgroup float sb_s[BN];
    if (has_scale && tid < BN) sb_s[tid] = (n0 + tid < N) ? scale_b[n0 + tid] : 0.0f;

    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(K, M));
    auto tB = tensor<device int8_t, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(K, N));
    auto sA = tA.slice(0, (int)m0);
    auto sB = tB.slice(0, (int)n0);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, -1, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(sA, sB, cT);
    if (has_scale) threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_scale) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                uint lm = (uint)coord[1];
                uint ln = (uint)coord[0];
                if (m0 + lm < M && n0 + ln < N) Out[(ulong)(m0 + lm) * N + (n0 + ln)] = bfloat(cT[i] * sb_s[ln]);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);
                uint lm = (uint)coord[1];
                uint ln = (uint)coord[0];
                if (m0 + lm < M && n0 + ln < N) Out[(ulong)(m0 + lm) * N + (n0 + ln)] = bfloat(cT[i]);
            }
        }
    }
}
