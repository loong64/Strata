// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// src/quant/loongarch/act_lsx.cpp - LSX (128-bit) activation quantizers.
#include "tier_common.hpp"

#include "../registry.hpp"
#include "strata/quant/act.hpp"

namespace strata::quant {
namespace lsx {

#include "loongarch_helpers.inc"
#include "loongarch_act.inc"

void quantize_q8_K(const float* STRATA_RESTRICT x, void* STRATA_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;
    block_q8_K* STRATA_RESTRICT y = static_cast<block_q8_K*>(vy);

    const __m128i v_max127 = __lsx_vreplgr2vr_w(127);
    const __m128i v_min128 = __lsx_vreplgr2vr_w(-128);
    const __m128i v_abs_mask = __lsx_vreplgr2vr_w(0x7fffffff);

    for (int64_t i = 0; i < nb; ++i) {
        __m128 vmax = (__m128) __lsx_vldi(0);
        for (int j = 0; j < QK_K; j += 16) {
            __m128 v0 = (__m128) __lsx_vand_v(__lsx_vld(x + j + 0, 0), v_abs_mask);
            __m128 v1 = (__m128) __lsx_vand_v(__lsx_vld(x + j + 4, 0), v_abs_mask);
            __m128 v2 = (__m128) __lsx_vand_v(__lsx_vld(x + j + 8, 0), v_abs_mask);
            __m128 v3 = (__m128) __lsx_vand_v(__lsx_vld(x + j + 12, 0), v_abs_mask);
            vmax = __lsx_vfmax_s(vmax, __lsx_vfmax_s(__lsx_vfmax_s(v0, v1), __lsx_vfmax_s(v2, v3)));
        }
        __m128 m1 = __lsx_vfmax_s(vmax, (__m128) __lsx_vshuf4i_w(vmax, 0x4e));
        __m128 m2 = __lsx_vfmax_s(m1, (__m128) __lsx_vshuf4i_w(m1, 0xb1));
        float amax = ((v4f32) m2)[0];
        if (!amax) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, QK_K);
            std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }
        // Match exact sign of first element attaining amax
        float max_val = 0.0f;
        for (int j = 0; j < QK_K; ++j) {
            if (std::fabs(x[j]) == amax) {
                max_val = x[j];
                break;
            }
        }
        const float iscale = -127.0f / max_val;
        const __m128 vscale = __lsx_vreplfr2vr_s(iscale);

        for (int j = 0; j < QK_K; j += 16) {
            __m128i q0 = __lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(x + j + 0, 0), vscale));
            __m128i q1 = __lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(x + j + 4, 0), vscale));
            __m128i q2 = __lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(x + j + 8, 0), vscale));
            __m128i q3 = __lsx_vftint_w_s(__lsx_vfmul_s((__m128) __lsx_vld(x + j + 12, 0), vscale));
            q0 = __lsx_vmax_w(__lsx_vmin_w(q0, v_max127), v_min128);
            q1 = __lsx_vmax_w(__lsx_vmin_w(q1, v_max127), v_min128);
            q2 = __lsx_vmax_w(__lsx_vmin_w(q2, v_max127), v_min128);
            q3 = __lsx_vmax_w(__lsx_vmin_w(q3, v_max127), v_min128);
            __m128i h01 = __lsx_vpickev_h(q1, q0);
            __m128i h23 = __lsx_vpickev_h(q3, q2);
            __m128i b16 = __lsx_vpickev_b(h23, h01);
            __lsx_vst(b16, y[i].qs + j, 0);

            __m128i s_h = __lsx_vhaddw_h_b(b16, b16);
            __m128i s_w = __lsx_vhaddw_w_h(s_h, s_h);
            __m128i s_d = __lsx_vhaddw_d_w(s_w, s_w);
            int32_t bsum = (int32_t) (__lsx_vpickve2gr_d(s_d, 0) + __lsx_vpickve2gr_d(s_d, 1));
            y[i].bsums[j >> 4] = (int16_t) bsum;
        }
        y[i].d = 1.0f / iscale;
        x += QK_K;
    }
}

}  // namespace lsx

namespace {
const ActKernel kTable[] = {
    {lsx::quantize_q8_0, Type::Q8_0, Arith::LoongArch, Isa::Lsx, "lsx_q8_0"},
    {lsx::quantize_q8_1, Type::Q8_1, Arith::LoongArch, Isa::Lsx, "lsx_q8_1"},
    {lsx::quantize_q8_K, Type::Q8_K, Arith::LoongArch, Isa::Lsx, "lsx_q8_K"},
};
}  // namespace

ActTable lsx_act_table() noexcept { return {kTable, (int) (sizeof kTable / sizeof kTable[0])}; }

}  // namespace strata::quant
