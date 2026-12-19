// dp4a for RDNA1 (gfx1010 / gfx1012): the signed four-lane byte dot product, c + sum_k (signed byte k of a) * (signed byte k of b),
// accumulated modulo 2^32, with the same semantics as STRATA_DP4A in kernels/dp4a.hpp.  These chips have no dot instruction.
//
// The body is plain integer C++ (plus empty asm statements as fusion barriers).  The AMDGPU back end turns the byte extractions into
// sub-dword (SDWA) operand selects of the 24-bit integer multiply and adds the products with three-input adds; a and b may be the
// same register and c is only an input.  No dot instruction is used.  The function exists only when compiling for gfx1010 or gfx1012.
//
// intrinsics.hpp calls this from its gfx1010 / gfx1012 branch.
#pragma once

#include <cstdint>

#if defined(__gfx1010__) || defined(__gfx1012__)

namespace strata::hip_compat {

__device__ __forceinline__ int dp4a_rdna1(int a, int b, int c) {
    // Issue #8208: RDNA1 SDWA inline asm avoids VGPR blowup and restores ~3.3x prompt speed on gfx1010.
    int lo, hi;
    asm("v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0\n"
        "v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1\n"
        "v_add3_u32 %0, %1, %2, %0\n"
        "v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2\n"
        "v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3\n"
        "v_add3_u32 %0, %1, %2, %0\n"
        : "+&v"(c), "=&v"(lo), "=&v"(hi) : "v"(a), "v"(b));
    return c;
}

}  // namespace strata::hip_compat

#endif
