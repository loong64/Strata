// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// src/quant/loongarch/tier_common.hpp - shared setup for LoongArch64 LSX/LASX quant tiers.
#pragma once

#define STRATA_QUANT_TABLES
#include "../internal.hpp"

#include <lsxintrin.h>
#if defined(__loongarch_asx)
#include <lasxintrin.h>
#endif

#include <cassert>
#include <cstdlib>

#if !defined(__loongarch_sx)
#error "the LoongArch tier needs at least LSX (-mlsx)"
#endif

#define UNUSED(x) (void) (x)

static inline __m128 strata_lsx_repl_f32(float val) {
    v4f32 r = {val, val, val, val};
    return (__m128) r;
}
#ifndef __lsx_vreplfr2vr_s
#define __lsx_vreplfr2vr_s(v) strata_lsx_repl_f32(v)
#endif
#if defined(__loongarch_asx)
static inline __m256 strata_lasx_repl_f32(float val) {
    v8f32 r = {val, val, val, val, val, val, val, val};
    return (__m256) r;
}
#ifndef __lasx_xvreplfr2vr_s
#define __lasx_xvreplfr2vr_s(v) strata_lasx_repl_f32(v)
#endif
#endif

namespace strata::quant {
inline float h2f(uint16_t h) { return fp16_to_fp32(h); }
inline uint16_t f2h(float f) { return fp32_to_fp16(f); }
}  // namespace strata::quant
