// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// src/quant/loongarch/act_lasx.cpp - LASX (256-bit) activation quantizers.
#include "tier_common.hpp"

#include "../registry.hpp"
#include "strata/quant/act.hpp"

namespace strata::quant {
namespace lasx {

#include "loongarch_helpers.inc"
#include "loongarch_act.inc"

void quantize_q8_K(const float* STRATA_RESTRICT x, void* STRATA_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;
    block_q8_K* STRATA_RESTRICT y = static_cast<block_q8_K*>(vy);

    const __m256i v_max127 = __lasx_xvreplgr2vr_w(127);
    const __m256i v_min128 = __lasx_xvreplgr2vr_w(-128);
    const __m256i v_abs_mask = __lasx_xvreplgr2vr_w(0x7fffffff);

    for (int64_t i = 0; i < nb; ++i) {
        __m256 vmax0 = (__m256) __lasx_xvldi(0);
        __m256 vmax1 = (__m256) __lasx_xvldi(0);
        for (int j = 0; j < QK_K; j += 32) {
            __m256 v0 = (__m256) __lasx_xvand_v(__lasx_xvld(x + j + 0, 0), v_abs_mask);
            __m256 v1 = (__m256) __lasx_xvand_v(__lasx_xvld(x + j + 8, 0), v_abs_mask);
            __m256 v2 = (__m256) __lasx_xvand_v(__lasx_xvld(x + j + 16, 0), v_abs_mask);
            __m256 v3 = (__m256) __lasx_xvand_v(__lasx_xvld(x + j + 24, 0), v_abs_mask);
            vmax0 = __lasx_xvfmax_s(vmax0, __lasx_xvfmax_s(v0, v1));
            vmax1 = __lasx_xvfmax_s(vmax1, __lasx_xvfmax_s(v2, v3));
        }
        __m256 vm = __lasx_xvfmax_s(vmax0, vmax1);
        __m128 vlo = lasx_extractf128(vm, 0);
        __m128 vhi = lasx_extractf128(vm, 1);
        __m128 m0 = __lsx_vfmax_s(vlo, vhi);
        __m128 m1 = __lsx_vfmax_s(m0, (__m128) __lsx_vshuf4i_w(m0, 0x4e));
        __m128 m2 = __lsx_vfmax_s(m1, (__m128) __lsx_vshuf4i_w(m1, 0xb1));
        float amax = ((v4f32) m2)[0];
        if (!amax) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }
        float max_val = 0.0f;
        for (int j = 0; j < QK_K; ++j) {
            if (std::fabs(x[j]) == amax) {
                max_val = x[j];
                break;
            }
        }
        const float iscale = -127.0f / max_val;
        const __m256 vscale = __lasx_xvreplfr2vr_s(iscale);

        for (int j = 0; j < QK_K; j += 32) {
            __m256i q0 = __lasx_xvftint_w_s(__lasx_xvfmul_s((__m256) __lasx_xvld(x + j + 0, 0), vscale));
            __m256i q1 = __lasx_xvftint_w_s(__lasx_xvfmul_s((__m256) __lasx_xvld(x + j + 8, 0), vscale));
            __m256i q2 = __lasx_xvftint_w_s(__lasx_xvfmul_s((__m256) __lasx_xvld(x + j + 16, 0), vscale));
            __m256i q3 = __lasx_xvftint_w_s(__lasx_xvfmul_s((__m256) __lasx_xvld(x + j + 24, 0), vscale));
            q0 = __lasx_xvmax_w(__lasx_xvmin_w(q0, v_max127), v_min128);
            q1 = __lasx_xvmax_w(__lasx_xvmin_w(q1, v_max127), v_min128);
            q2 = __lasx_xvmax_w(__lasx_xvmin_w(q2, v_max127), v_min128);
            q3 = __lasx_xvmax_w(__lasx_xvmin_w(q3, v_max127), v_min128);
            // Each q_k has [lo 4 | hi 4]. Pack q0..q1 -> 16 int8 (for j+0..15) and q2..q3 -> 16 int8 (for j+16..31)
            __m256i h01 = __lasx_xvpickev_h(q1, q0);
            __m256i h23 = __lasx_xvpickev_h(q3, q2);
            // In-lane layout of h01: lane0=[q0[0..3], q1[0..3]], lane1=[q0[4..7], q1[4..7]] -> fix order with xvpermi.d
            h01 = __lasx_xvpermi_d(h01, 0xd8);  // [q0[0..3], q0[4..7], q1[0..3], q1[4..7]]
            h23 = __lasx_xvpermi_d(h23, 0xd8);  // [q2[0..3], q2[4..7], q3[0..3], q3[4..7]]
            __m256i b32 = __lasx_xvpickev_b(h23, h01);
            b32 = __lasx_xvpermi_d(b32, 0xd8);  // [j+0..15 | j+16..31]
            __lasx_xvst(b32, y[i].qs + j, 0);

            // Compute two 16-element bsums in parallel across the two 128-bit lanes
            __m256i s_h = __lasx_xvhaddw_h_b(b32, b32);
            __m256i s_w = __lasx_xvhaddw_w_h(s_h, s_h);
            __m256i s_d = __lasx_xvhaddw_d_w(s_w, s_w);
            int32_t bsum0 = (int32_t) (__lasx_xvpickve2gr_d(s_d, 0) + __lasx_xvpickve2gr_d(s_d, 1));
            int32_t bsum1 = (int32_t) (__lasx_xvpickve2gr_d(s_d, 2) + __lasx_xvpickve2gr_d(s_d, 3));
            y[i].bsums[(j >> 4) + 0] = (int16_t) bsum0;
            y[i].bsums[(j >> 4) + 1] = (int16_t) bsum1;
        }
        y[i].d = 1.0f / iscale;
        x += QK_K;
    }
}

}  // namespace lasx

namespace {
const ActKernel kTable[] = {
    {lasx::quantize_q8_0, Type::Q8_0, Arith::LoongArch, Isa::Lasx, "lasx_q8_0"},
    {lasx::quantize_q8_1, Type::Q8_1, Arith::LoongArch, Isa::Lasx, "lasx_q8_1"},
    {lasx::quantize_q8_K, Type::Q8_K, Arith::LoongArch, Isa::Lasx, "lasx_q8_K"},
};
}  // namespace

ActTable lasx_act_table() noexcept { return {kTable, (int) (sizeof kTable / sizeof kTable[0])}; }

}  // namespace strata::quant
