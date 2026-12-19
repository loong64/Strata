// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// src/quant/loongarch/dot_lasx.cpp - LASX (256-bit) dot-product kernels + 4-row shared-activation dot_x4 kernels.
#include "tier_common.hpp"

#include "../generic.hpp"
#include "../registry.hpp"
#include "strata/quant/dot.hpp"

namespace strata::quant {
namespace lasx {

#include "loongarch_helpers.inc"
#include "loongarch_dots.inc"

// Optimized LASX 256-bit IQ4_XS x Q8_K: pure-LASX 32-byte load + 2x xvshuf.b + xvpermi.q (zero volatile inline asm)
// and 2-instruction xvmulwev.h.b + xvmaddwod.h.b.
void dot_iq4_xs_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const block_iq4_xs* STRATA_RESTRICT x = static_cast<const block_iq4_xs*>(vx);
    const block_q8_K* STRATA_RESTRICT y = static_cast<const block_q8_K*>(vy);

    const __m128i v128 = __lsx_vld((const __m128i*) kvalues_iq4nl, 0);
    const __m256i values256 = lasx_insertf128(v128, v128);

    __m256 accum = (__m256) __lasx_xvldi(0);

    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t* qs = x[ibl].qs;
        const int8_t* q8 = y[ibl].qs;
        uint16_t sh = x[ibl].scales_h;
        __m256i sumi1 = __lasx_xvldi(0);
        __m256i sumi2 = __lasx_xvldi(0);
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const __m256i q4pair = __lasx_xvld((const __m256i*) qs, 0); qs += 32;
            const __m256i q8b_1 = __lasx_xvld((const __m256i*) q8, 0);
            const __m256i q8b_2 = __lasx_xvld((const __m256i*) (q8 + 32), 0); q8 += 64;

            const __m256i q4_lo = __lasx_xvshuf_b(values256, values256, __lasx_xvandi_b(q4pair, 0xf));
            const __m256i q4_hi = __lasx_xvshuf_b(values256, values256, __lasx_xvsrli_b(q4pair, 4));
            const __m256i q4b_1 = __lasx_xvpermi_q(q4_hi, q4_lo, 0x20);
            const __m256i q4b_2 = __lasx_xvpermi_q(q4_hi, q4_lo, 0x31);

            const __m256i p16_1 = __lasx_xvmaddwod_h_b(__lasx_xvmulwev_h_b(q4b_1, q8b_1), q4b_1, q8b_1);
            const __m256i p16_2 = __lasx_xvmaddwod_h_b(__lasx_xvmulwev_h_b(q4b_2, q8b_2), q4b_2, q8b_2);

            const int16_t ls1 = ((x[ibl].scales_l[ib / 2] & 0xf) | ((sh << 4) & 0x30)) - 32;
            const int16_t ls2 = ((x[ibl].scales_l[ib / 2] >> 4) | ((sh << 2) & 0x30)) - 32;
            sh >>= 4;
            const __m256i s1v = __lasx_xvreplgr2vr_h(ls1);
            const __m256i s2v = __lasx_xvreplgr2vr_h(ls2);
            sumi1 = __lasx_xvmaddwod_w_h(__lasx_xvmaddwev_w_h(sumi1, p16_1, s1v), p16_1, s1v);
            sumi2 = __lasx_xvmaddwod_w_h(__lasx_xvmaddwev_w_h(sumi2, p16_2, s2v), p16_2, s2v);
        }
        accum = __lasx_xvfmadd_s(__lasx_xvreplfr2vr_s(h2f(x[ibl].d) * y[ibl].d),
                                 __lasx_xvffint_s_w(__lasx_xvadd_w(sumi1, sumi2)), accum);
    }

    *s = hsum_float_8(accum);
}

// 4-row shared-activation LASX kernel for IQ4_XS x Q8_K (pure-LASX, zero volatile asm).
void dot_x4_iq4_xs_q8_K(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const uint8_t* base = static_cast<const uint8_t*>(w_base);
    const block_iq4_xs* STRATA_RESTRICT x0 = reinterpret_cast<const block_iq4_xs*>(base + 0 * row_bytes);
    const block_iq4_xs* STRATA_RESTRICT x1 = reinterpret_cast<const block_iq4_xs*>(base + 1 * row_bytes);
    const block_iq4_xs* STRATA_RESTRICT x2 = reinterpret_cast<const block_iq4_xs*>(base + 2 * row_bytes);
    const block_iq4_xs* STRATA_RESTRICT x3 = reinterpret_cast<const block_iq4_xs*>(base + 3 * row_bytes);
    const block_q8_K* STRATA_RESTRICT y = static_cast<const block_q8_K*>(vy);

    const __m128i v128 = __lsx_vld((const __m128i*) kvalues_iq4nl, 0);
    const __m256i values256 = lasx_insertf128(v128, v128);

    __m256 acc0 = (__m256) __lasx_xvldi(0);
    __m256 acc1 = (__m256) __lasx_xvldi(0);
    __m256 acc2 = (__m256) __lasx_xvldi(0);
    __m256 acc3 = (__m256) __lasx_xvldi(0);

    for (int ibl = 0; ibl < nb; ++ibl) {
        const int8_t* q8 = y[ibl].qs;
        const float yd = y[ibl].d;

        const uint8_t* qs0 = x0[ibl].qs;
        const uint8_t* qs1 = x1[ibl].qs;
        const uint8_t* qs2 = x2[ibl].qs;
        const uint8_t* qs3 = x3[ibl].qs;
        uint16_t sh0 = x0[ibl].scales_h;
        uint16_t sh1 = x1[ibl].scales_h;
        uint16_t sh2 = x2[ibl].scales_h;
        uint16_t sh3 = x3[ibl].scales_h;

        __m256i s0a = __lasx_xvldi(0), s0b = __lasx_xvldi(0);
        __m256i s1a = __lasx_xvldi(0), s1b = __lasx_xvldi(0);
        __m256i s2a = __lasx_xvldi(0), s2b = __lasx_xvldi(0);
        __m256i s3a = __lasx_xvldi(0), s3b = __lasx_xvldi(0);

        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const __m256i q8b_1 = __lasx_xvld((const __m256i*) q8, 0);
            const __m256i q8b_2 = __lasx_xvld((const __m256i*) (q8 + 32), 0);
            q8 += 64;

#define IQ4XS_ROW_STEP(QSP, XROW, SH, SA, SB)                                                                            \
    do {                                                                                                                 \
        const __m256i q4pair = __lasx_xvld((const __m256i*) (QSP), 0);                                                   \
        (QSP) += 32;                                                                                                     \
        const __m256i q4_lo = __lasx_xvshuf_b(values256, values256, __lasx_xvandi_b(q4pair, 0xf));                       \
        const __m256i q4_hi = __lasx_xvshuf_b(values256, values256, __lasx_xvsrli_b(q4pair, 4));                         \
        const __m256i q4b_1 = __lasx_xvpermi_q(q4_hi, q4_lo, 0x20);                                                      \
        const __m256i q4b_2 = __lasx_xvpermi_q(q4_hi, q4_lo, 0x31);                                                      \
        const __m256i p16_1 = __lasx_xvmaddwod_h_b(__lasx_xvmulwev_h_b(q4b_1, q8b_1), q4b_1, q8b_1);                     \
        const __m256i p16_2 = __lasx_xvmaddwod_h_b(__lasx_xvmulwev_h_b(q4b_2, q8b_2), q4b_2, q8b_2);                     \
        const int16_t ls1 = (((XROW)[ibl].scales_l[ib / 2] & 0xf) | (((SH) << 4) & 0x30)) - 32;                          \
        const int16_t ls2 = (((XROW)[ibl].scales_l[ib / 2] >> 4) | (((SH) << 2) & 0x30)) - 32;                           \
        (SH) >>= 4;                                                                                                      \
        const __m256i s1v = __lasx_xvreplgr2vr_h(ls1);                                                                   \
        const __m256i s2v = __lasx_xvreplgr2vr_h(ls2);                                                                   \
        (SA) = __lasx_xvmaddwod_w_h(__lasx_xvmaddwev_w_h((SA), p16_1, s1v), p16_1, s1v);                                 \
        (SB) = __lasx_xvmaddwod_w_h(__lasx_xvmaddwev_w_h((SB), p16_2, s2v), p16_2, s2v);                                 \
    } while (0)

            IQ4XS_ROW_STEP(qs0, x0, sh0, s0a, s0b);
            IQ4XS_ROW_STEP(qs1, x1, sh1, s1a, s1b);
            IQ4XS_ROW_STEP(qs2, x2, sh2, s2a, s2b);
            IQ4XS_ROW_STEP(qs3, x3, sh3, s3a, s3b);
#undef IQ4XS_ROW_STEP
        }
        acc0 = __lasx_xvfmadd_s(__lasx_xvreplfr2vr_s(h2f(x0[ibl].d) * yd), __lasx_xvffint_s_w(__lasx_xvadd_w(s0a, s0b)), acc0);
        acc1 = __lasx_xvfmadd_s(__lasx_xvreplfr2vr_s(h2f(x1[ibl].d) * yd), __lasx_xvffint_s_w(__lasx_xvadd_w(s1a, s1b)), acc1);
        acc2 = __lasx_xvfmadd_s(__lasx_xvreplfr2vr_s(h2f(x2[ibl].d) * yd), __lasx_xvffint_s_w(__lasx_xvadd_w(s2a, s2b)), acc2);
        acc3 = __lasx_xvfmadd_s(__lasx_xvreplfr2vr_s(h2f(x3[ibl].d) * yd), __lasx_xvffint_s_w(__lasx_xvadd_w(s3a, s3b)), acc3);
    }

    out[0] = hsum_float_8(acc0);
    out[1] = hsum_float_8(acc1);
    out[2] = hsum_float_8(acc2);
    out[3] = hsum_float_8(acc3);
}

// 4-row shared-activation LASX kernel for Q8_0 x Q8_0 (bit-identical to 4x dot_q8_0_q8_0).
void dot_x4_q8_0_q8_0(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    assert(n % QK8_0 == 0);
    const int nb = n / QK8_0;
    const uint8_t* base = static_cast<const uint8_t*>(w_base);
    const block_q8_0* STRATA_RESTRICT x0 = reinterpret_cast<const block_q8_0*>(base + 0 * row_bytes);
    const block_q8_0* STRATA_RESTRICT x1 = reinterpret_cast<const block_q8_0*>(base + 1 * row_bytes);
    const block_q8_0* STRATA_RESTRICT x2 = reinterpret_cast<const block_q8_0*>(base + 2 * row_bytes);
    const block_q8_0* STRATA_RESTRICT x3 = reinterpret_cast<const block_q8_0*>(base + 3 * row_bytes);
    const block_q8_0* STRATA_RESTRICT y = static_cast<const block_q8_0*>(vy);

    __m256 acc0 = (__m256) __lasx_xvldi(0);
    __m256 acc1 = (__m256) __lasx_xvldi(0);
    __m256 acc2 = (__m256) __lasx_xvldi(0);
    __m256 acc3 = (__m256) __lasx_xvldi(0);

    for (int ib = 0; ib < nb; ++ib) {
        const float yd = h2f(y[ib].d);
        const __m256i qy = __lasx_xvld((const __m256i*) y[ib].qs, 0);
        acc0 = __lasx_xvfmadd_s(__lasx_xvreplfr2vr_s(h2f(x0[ib].d) * yd), mul_sum_i8_pairs_float(__lasx_xvld((const __m256i*) x0[ib].qs, 0), qy), acc0);
        acc1 = __lasx_xvfmadd_s(__lasx_xvreplfr2vr_s(h2f(x1[ib].d) * yd), mul_sum_i8_pairs_float(__lasx_xvld((const __m256i*) x1[ib].qs, 0), qy), acc1);
        acc2 = __lasx_xvfmadd_s(__lasx_xvreplfr2vr_s(h2f(x2[ib].d) * yd), mul_sum_i8_pairs_float(__lasx_xvld((const __m256i*) x2[ib].qs, 0), qy), acc2);
        acc3 = __lasx_xvfmadd_s(__lasx_xvreplfr2vr_s(h2f(x3[ib].d) * yd), mul_sum_i8_pairs_float(__lasx_xvld((const __m256i*) x3[ib].qs, 0), qy), acc3);
    }

    out[0] = hsum_float_8(acc0);
    out[1] = hsum_float_8(acc1);
    out[2] = hsum_float_8(acc2);
    out[3] = hsum_float_8(acc3);
}

// 4-row shared-activation LASX kernel for IQ4_NL x Q8_0.
void dot_x4_iq4_nl_q8_0(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    assert(n % QK4_NL == 0);
    const int nb = n / QK4_NL;
    const uint8_t* base = static_cast<const uint8_t*>(w_base);
    const block_iq4_nl* STRATA_RESTRICT x0 = reinterpret_cast<const block_iq4_nl*>(base + 0 * row_bytes);
    const block_iq4_nl* STRATA_RESTRICT x1 = reinterpret_cast<const block_iq4_nl*>(base + 1 * row_bytes);
    const block_iq4_nl* STRATA_RESTRICT x2 = reinterpret_cast<const block_iq4_nl*>(base + 2 * row_bytes);
    const block_iq4_nl* STRATA_RESTRICT x3 = reinterpret_cast<const block_iq4_nl*>(base + 3 * row_bytes);
    const block_q8_0* STRATA_RESTRICT y = static_cast<const block_q8_0*>(vy);

    const __m128i values128 = __lsx_vld((const __m128i*) kvalues_iq4nl, 0);
    const __m256i mone = __lasx_xvreplgr2vr_h(1);

    __m256 acc0 = (__m256) __lasx_xvldi(0);
    __m256 acc1 = (__m256) __lasx_xvldi(0);
    __m256 acc2 = (__m256) __lasx_xvldi(0);
    __m256 acc3 = (__m256) __lasx_xvldi(0);

    for (int ib = 0; ib < nb; ++ib) {
        const float yd = h2f(y[ib].d);
        const __m256i q8b = __lasx_xvld((const __m256i*) y[ib].qs, 0);

#define IQ4NL_ROW_STEP(XROW, ACC)                                                                                        \
    do {                                                                                                                 \
        const __m128i q4bits = __lsx_vld((const __m128i*) (XROW)[ib].qs, 0);                                             \
        const __m256i q4b = lasx_insertf128(__lsx_vshuf_b(values128, values128, __lsx_vsrli_b(q4bits, 4)),               \
                                            __lsx_vshuf_b(values128, values128, __lsx_vandi_b(q4bits, 0xf)));            \
        const __m256i p16 = mul_add_epi8(q4b, q8b);                                                                      \
        const __m256i p32 = lasx_madd_h(p16, mone);                                                                      \
        (ACC) = __lasx_xvfmadd_s(__lasx_xvreplfr2vr_s(yd * h2f((XROW)[ib].d)), __lasx_xvffint_s_w(p32), (ACC));          \
    } while (0)

        IQ4NL_ROW_STEP(x0, acc0);
        IQ4NL_ROW_STEP(x1, acc1);
        IQ4NL_ROW_STEP(x2, acc2);
        IQ4NL_ROW_STEP(x3, acc3);
#undef IQ4NL_ROW_STEP
    }

    out[0] = hsum_float_8(acc0);
    out[1] = hsum_float_8(acc1);
    out[2] = hsum_float_8(acc2);
    out[3] = hsum_float_8(acc3);
}

}  // namespace lasx

namespace {

#define ENTRY(W, A, N) {lasx::dot_##N, Type::W, Type::A, Arith::LoongArch, Isa::Lasx, "lasx_" #N}

const DotKernel kTable[] = {
    ENTRY(Q4_0, Q8_0, q4_0_q8_0),
    ENTRY(Q4_1, Q8_1, q4_1_q8_1),
    ENTRY(Q5_0, Q8_0, q5_0_q8_0),
    ENTRY(Q5_1, Q8_1, q5_1_q8_1),
    ENTRY(Q8_0, Q8_0, q8_0_q8_0),
    ENTRY(IQ4_NL, Q8_0, iq4_nl_q8_0),
    ENTRY(Q2_K, Q8_K, q2_K_q8_K),
    ENTRY(Q3_K, Q8_K, q3_K_q8_K),
    ENTRY(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY(Q5_K, Q8_K, q5_K_q8_K),
    ENTRY(Q6_K, Q8_K, q6_K_q8_K),
    ENTRY(IQ1_S, Q8_K, iq1_s_q8_K),
    ENTRY(IQ2_XXS, Q8_K, iq2_xxs_q8_K),
    ENTRY(IQ2_XS, Q8_K, iq2_xs_q8_K),
    ENTRY(IQ2_S, Q8_K, iq2_s_q8_K),
    ENTRY(IQ3_XXS, Q8_K, iq3_xxs_q8_K),
    ENTRY(IQ3_S, Q8_K, iq3_s_q8_K),
    {lasx::dot_iq4_xs_q8_K_opt, Type::IQ4_XS, Type::Q8_K, Arith::LoongArch, Isa::Lasx, "lasx_iq4_xs_q8_K"},
};

const DotX4Kernel kX4Table[] = {
    {lasx::dot_x4_iq4_xs_q8_K, Type::IQ4_XS, Type::Q8_K, Arith::LoongArch, Isa::Lasx, "lasx_x4_iq4_xs_q8_K"},
    {lasx::dot_x4_q8_0_q8_0, Type::Q8_0, Type::Q8_0, Arith::LoongArch, Isa::Lasx, "lasx_x4_q8_0_q8_0"},
    {lasx::dot_x4_iq4_nl_q8_0, Type::IQ4_NL, Type::Q8_0, Arith::LoongArch, Isa::Lasx, "lasx_x4_iq4_nl_q8_0"},
};

#undef ENTRY

}  // namespace

DotTable lasx_dot_table() noexcept { return {kTable, (int) (sizeof kTable / sizeof kTable[0])}; }
DotX4Table lasx_dot_x4_table() noexcept { return {kX4Table, (int) (sizeof kX4Table / sizeof kX4Table[0])}; }

}  // namespace strata::quant
