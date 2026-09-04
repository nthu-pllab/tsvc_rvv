#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stddef.h>
#include "common.h"
#include "array_defs.h"

#ifdef __riscv_vector
#include <riscv_vector.h>
#endif

/* Zicbop prefetch.r via .insn (ORI hint space: funct3=6, rd=x0, imm[4:0]=1)
 * so it assembles under plain -march=rv64gcv; executes as a NOP on cores
 * without Zicbop. */
#define PREFETCH_R(addr) \
    __asm__ volatile (".insn i 0x13, 6, x0, %0, 1" :: "r" (addr))

#ifdef __riscv_vector
/* Vector prefetch sequence, vlen256 + e32m8 only (64 indices in 8 regs),
 * fully unrolled: extract every index straight from the register group --
 * no memory spill. The group is viewed as 8x u64m1; each register is walked
 * with vslidedown.vi/vmv.x.s (4x 64-bit extracts = 8 indices per register,
 * two 32-bit indices per extract) and prefetch.r is issued on base[idx]. */
static inline void prefetch_gather_vlen256_m8(const real_t *base, vuint32m8_t vidx)
{
    vuint64m8_t v64 = __riscv_vreinterpret_v_u32m8_u64m8(vidx);
    vuint64m1_t r;
    uint64_t t;

    r = __riscv_vget_v_u64m8_u64m1(v64, 0);
    t = __riscv_vmv_x_s_u64m1_u64(r);
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 1, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 2, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 3, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));

    r = __riscv_vget_v_u64m8_u64m1(v64, 1);
    t = __riscv_vmv_x_s_u64m1_u64(r);
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 1, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 2, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 3, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));

    r = __riscv_vget_v_u64m8_u64m1(v64, 2);
    t = __riscv_vmv_x_s_u64m1_u64(r);
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 1, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 2, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 3, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));

    r = __riscv_vget_v_u64m8_u64m1(v64, 3);
    t = __riscv_vmv_x_s_u64m1_u64(r);
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 1, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 2, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 3, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));

    r = __riscv_vget_v_u64m8_u64m1(v64, 4);
    t = __riscv_vmv_x_s_u64m1_u64(r);
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 1, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 2, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 3, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));

    r = __riscv_vget_v_u64m8_u64m1(v64, 5);
    t = __riscv_vmv_x_s_u64m1_u64(r);
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 1, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 2, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 3, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));

    r = __riscv_vget_v_u64m8_u64m1(v64, 6);
    t = __riscv_vmv_x_s_u64m1_u64(r);
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 1, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 2, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 3, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));

    r = __riscv_vget_v_u64m8_u64m1(v64, 7);
    t = __riscv_vmv_x_s_u64m1_u64(r);
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 1, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 2, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 3, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
}

/* Same idea at LMUL=1 (vlen256 + e32m1: 8 indices in one register), fully
 * unrolled: 4x 64-bit extracts, two 32-bit indices each. */
static inline void prefetch_gather_vlen256_m1(const real_t *base, vuint32m1_t vidx)
{
    vuint64m1_t r = __riscv_vreinterpret_v_u32m1_u64m1(vidx);
    uint64_t t;

    t = __riscv_vmv_x_s_u64m1_u64(r);
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 1, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 2, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
    t = __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(r, 3, 4));
    PREFETCH_R(base + (uint32_t)t);  PREFETCH_R(base + (t >> 32));
}
#endif

#ifndef STAGED
_Static_assert(sizeof(real_t) == sizeof(float),
               "intrinsic reference is RVV e32/f32-only (see RVV_STYLE.md 3)");
#endif

/* interprocedural helpers used by STAGED (original) stages; defined in tsvc.c */
void s151s(real_t a[LEN_1D], real_t b[LEN_1D], int m);
void s152s(real_t a[LEN_1D], real_t b[LEN_1D], real_t c[LEN_1D], int i);
int s471s(void);
real_t test(real_t* A);
real_t f(real_t a, real_t b);

/* ============================================================================
 * Unified reference source with a staged transformation sequence (conditional
 * compilation). Each sNNN_ref encodes the loop's LVP path as stages:
 *   default (no flag)              -> RVV-intrinsic realization = the reference.
 *   -DSTAGED [-DTRANSFORM_STAGE=k]  -> staged scalar transformation sequence:
 *        stage 0 = original loop; stages 1..k = successive scalar transforms.
 *        '>=' caps each loop at its deepest scalar stage; the intrinsic is NEVER
 *        selected under STAGED, so a scalar sweep stays pure compiler auto-vec.
 * Read a function top-down = the LVP: capability (intrinsic) first, then the
 * scalar stages down to the original. For a transform-gap loop the top scalar
 * stage auto-vectorizes; for a capability-gap loop it stays scalar (only the
 * intrinsic realizes the idiom) -- that transform/capability boundary is visible
 * in-source.
 * ============================================================================ */

real_t s000_ref(struct args_t *func_args)
{

//    linear dependence testing / no dependence

    initialise_arrays("s000");
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
#ifndef STAGED  /* intrinsic reference */
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t va = __riscv_vfadd_vf_f32m8(vb, 1.0f, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
#else  /* staged scalar source */
        for (int i = 0; i < LEN_1D; i++) a[i] = b[i] + 1;
#endif
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum("s000");

}

real_t s111_ref(struct args_t * func_args)
{

//    linear dependence testing
//    no dependence - vectorizable

    initialise_arrays("s111");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t n = LEN_1D / 2;
        const ptrdiff_t stride = 2 * (ptrdiff_t)sizeof(real_t);
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va_even = __riscv_vlse32_v_f32m8(&a[2*i], stride, vl);
            vfloat32m8_t vb_odd  = __riscv_vlse32_v_f32m8(&b[2*i + 1], stride, vl);
            vfloat32m8_t va_odd  = __riscv_vfadd_vv_f32m8(va_even, vb_odd, vl);
            __riscv_vsse32_v_f32m8(&a[2*i + 1], stride, va_odd, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 1; i < LEN_1D; i += 2) {
            a[i] = a[i - 1] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s111");
}

real_t s1111_ref(struct args_t * func_args)
{

//    no dependence - vectorizable
//    jump in data access

    initialise_arrays("s1111");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t n = LEN_1D / 2;
        const ptrdiff_t stride_a = 2 * (ptrdiff_t)sizeof(real_t);
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);

            vfloat32m8_t va = __riscv_vfmul_vv_f32m8(vc, vb, vl);
            va = __riscv_vfmacc_vv_f32m8(va, vd, vb, vl);
            va = __riscv_vfmacc_vv_f32m8(va, vc, vc, vl);
            va = __riscv_vfmacc_vv_f32m8(va, vd, vb, vl);
            va = __riscv_vfmacc_vv_f32m8(va, vd, vc, vl);

            __riscv_vsse32_v_f32m8(&a[2*i], stride_a, va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 0; i < LEN_1D/2; i++) {
            a[2*i] = c[i] * b[i] + d[i] * b[i] + c[i] * c[i] + d[i] * b[i] + d[i] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1111");
}

// %1.1

real_t s112_ref(struct args_t * func_args)
{

//    linear dependence testing
//    loop reversal

    initialise_arrays("s112");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(3, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = n; i > 0; i -= vl) {
            vl = __riscv_vsetvl_e32m8(i);
            size_t base = i - vl;
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[base], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(va, vb, vl);
            __riscv_vse32_v_f32m8(&a[base + 1], vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(3, 1); nl++) {
        for (int i = LEN_1D - 2; i >= 0; i--) {
            a[i+1] = a[i] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s112");
}

real_t s1112_ref(struct args_t * func_args)
{

//    linear dependence testing
//    loop reversal

    initialise_arrays("s1112");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(3, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t va = __riscv_vfadd_vf_f32m8(vb, 1.0f, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(3, 1); nl++) {
        for (int i = LEN_1D - 1; i >= 0; i--) {
            a[i] = b[i] + (real_t) 1.;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1112");
}

// %1.1

real_t s113_ref(struct args_t * func_args)
{

//    linear dependence testing
//    a(i)=a(1) but no actual dependence cycle

    initialise_arrays("s113");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t va = __riscv_vfadd_vf_f32m8(vb, a[0], vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 1; i < LEN_1D; i++) {
            a[i] = a[0] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s113");
}

real_t s1113_ref(struct args_t * func_args)
{

//    linear dependence testing
//    one iteration dependency on a(LEN_1D/2) but still vectorizable

    initialise_arrays("s1113");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t mid = LEN_1D / 2;
        size_t n = LEN_1D;
        size_t vl;

        real_t amid = a[mid];
        for (size_t i = 0; i < mid + 1; i += vl) {
            vl = __riscv_vsetvl_e32m8(mid + 1 - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t va = __riscv_vfadd_vf_f32m8(vb, amid, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }

        amid = a[mid];
        for (size_t i = mid + 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t va = __riscv_vfadd_vf_f32m8(vb, amid, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: scalar-replacement */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        real_t amid = a[LEN_1D/2];
        for (int i = 0; i <= LEN_1D/2; i++)       a[i] = amid + b[i];
        amid = a[LEN_1D/2];
        for (int i = LEN_1D/2+1; i < LEN_1D; i++)  a[i] = amid + b[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: index-set-split */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 0; i <= LEN_1D/2; i++)        a[i] = a[LEN_1D/2] + b[i];
        for (int i = LEN_1D/2+1; i < LEN_1D; i++)  a[i] = a[LEN_1D/2] + b[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* stage 0: as-written */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = a[LEN_1D/2] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1113");
}

// %1.1

real_t s114_ref(struct args_t * func_args)
{

//    linear dependence testing
//    transpose vectorization

    initialise_arrays("s114");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        const ptrdiff_t col_stride = (ptrdiff_t)(LEN_2D * sizeof(real_t));
        for (int i = 0; i < LEN_2D; i++) {
            size_t n = (size_t)i;
            size_t vl;
            for (size_t j = 0; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t vaa_col = __riscv_vlse32_v_f32m8(&aa[j][i], col_stride, vl);
                vfloat32m8_t vbb = __riscv_vle32_v_f32m8(&bb[i][j], vl);
                vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vaa_col, vbb, vl);
                __riscv_vse32_v_f32m8(&aa[i][j], vres, vl);
            }
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: node-split */
    real_t t114[LEN_2D];
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < i; j++) {
                t114[j] = aa[j][i];
            }
            for (int j = 0; j < i; j++) {
                aa[i][j] = t114[j] + bb[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < i; j++) {
                aa[i][j] = aa[j][i] + bb[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s114");
}

// %1.1

real_t s115_ref(struct args_t * func_args)
{

//    linear dependence testing
//    triangular saxpy loop

    initialise_arrays("s115");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1000, LEN_2D); nl++) {
        for (int j = 0; j < LEN_2D; j++) {
            size_t n = LEN_2D;
            size_t vl;
            real_t neg_aj = -a[j];
            for (size_t i = j + 1; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m8(n - i);
                vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
                vfloat32m8_t vaa = __riscv_vle32_v_f32m8(&aa[j][i], vl);
                va = __riscv_vfmacc_vf_f32m8(va, neg_aj, vaa, vl);
                __riscv_vse32_v_f32m8(&a[i], va, vl);
            }
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1000, LEN_2D); nl++) {
        for (int j = 0; j < LEN_2D; j++) {
            for (int i = j+1; i < LEN_2D; i++) {
                a[i] -= aa[j][i] * a[j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s115");
}

real_t s1115_ref(struct args_t * func_args)
{

//    linear dependence testing
//    triangular saxpy loop

    initialise_arrays("s1115");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(100, LEN_2D); nl++) {
        const ptrdiff_t stride_cc = (ptrdiff_t)(LEN_2D * sizeof(real_t));
        for (int i = 0; i < LEN_2D; i++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t j = 0; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t vaa = __riscv_vle32_v_f32m8(&aa[i][j], vl);
                vfloat32m8_t vbb = __riscv_vle32_v_f32m8(&bb[i][j], vl);
                vfloat32m8_t vcc = __riscv_vlse32_v_f32m8(&cc[j][i], stride_cc, vl);
                vaa = __riscv_vfmacc_vv_f32m8(vbb, vcc, vaa, vl);
                __riscv_vse32_v_f32m8(&aa[i][j], vaa, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(100, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                aa[i][j] = aa[i][j]*cc[j][i] + bb[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1115");
}

// %1.1

real_t s116_ref(struct args_t * func_args)
{

//    linear dependence testing
// [TSVC RVV] alternative enabling path (sound loop): base is a manual unroll-by-5 of
//   a[i]=a[i+1]*a[i]. Reroll -> unit-stride is the OPTIMAL codegen and is wanted on any target.
//   Additionally, IF the ISA has strided load/store (vlse/vsse), a topological reorder of the
//   5 statements (lead with the a[i+5] read, trail the a[i]= write) ENABLES vectorization of the
//   stride-5 loop directly -- functional but strided/suboptimal, not a substitute for reroll.

    initialise_arrays("s116");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t n = ((LEN_1D - 5 + 4) / 5) * 5;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t va_next = __riscv_vle32_v_f32m8(&a[i + 1], vl);
            va = __riscv_vfmul_vv_f32m8(va_next, va, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: node-split */
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_1D - 1; i++) {
            real_t t116 = a[i + 1];
            a[i] = t116 * a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: reroll */
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_1D - 1; i++) {
            a[i] = a[i + 1] * a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_1D - 5; i += 5) {
            a[i] = a[i + 1] * a[i];
            a[i + 1] = a[i + 2] * a[i + 1];
            a[i + 2] = a[i + 3] * a[i + 2];
            a[i + 3] = a[i + 4] * a[i + 3];
            a[i + 4] = a[i + 5] * a[i + 4];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s116");
}

// %1.1

real_t s118_ref(struct args_t * func_args)
{

//    linear dependence testing
//    potential dot product recursion

    initialise_arrays("s118");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        const ptrdiff_t stride_a_rev = -(ptrdiff_t)sizeof(real_t);
        const ptrdiff_t stride_bb_col = (ptrdiff_t)(LEN_2D * sizeof(real_t));
        for (int i = 1; i < LEN_2D; i++) {
            size_t n = (size_t)i;
            size_t vl;
            vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(a[i], 1);
            for (size_t j = 0; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t vbb_col = __riscv_vlse32_v_f32m8(&bb[j][i], stride_bb_col, vl);
                vfloat32m8_t va_rev = __riscv_vlse32_v_f32m8(&a[i - 1 - j], stride_a_rev, vl);
                vfloat32m8_t vprod = __riscv_vfmul_vv_f32m8(vbb_col, va_rev, vl);
                vsum = __riscv_vfredusum_vs_f32m8_f32m1(vprod, vsum, vl);
            }
            a[i] = __riscv_vfmv_f_s_f32m1_f32(vsum);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: reversal */
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            for (int m = 0; m < i; m++) {
                a[i] += bb[i-m-1][i] * a[m];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            for (int j = 0; j <= i - 1; j++) {
                a[i] += bb[j][i] * a[i-j-1];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s118");
}

// %1.1

real_t s119_ref(struct args_t * func_args)
{

//    linear dependence testing
//    no dependence - vectorizable

    initialise_arrays("s119");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t j = 1; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t vaa_prev = __riscv_vle32_v_f32m8(&aa[i-1][j-1], vl);
                vfloat32m8_t vbb = __riscv_vle32_v_f32m8(&bb[i][j], vl);
                vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vaa_prev, vbb, vl);
                __riscv_vse32_v_f32m8(&aa[i][j], vres, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            for (int j = 1; j < LEN_2D; j++) {
                aa[i][j] = aa[i-1][j-1] + bb[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s119");
}

real_t s1119_ref(struct args_t * func_args)
{

//    linear dependence testing
//    no dependence - vectorizable

    initialise_arrays("s1119");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t j = 0; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t vaa_prev = __riscv_vle32_v_f32m8(&aa[i-1][j], vl);
                vfloat32m8_t vbb = __riscv_vle32_v_f32m8(&bb[i][j], vl);
                vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vaa_prev, vbb, vl);
                __riscv_vse32_v_f32m8(&aa[i][j], vres, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                aa[i][j] = aa[i-1][j] + bb[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1119");
}

real_t s121_ref(struct args_t * func_args)
{

//    induction variable recognition
//    loop with possible ambiguity because of scalar store

    initialise_arrays("s121");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(3, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va_next = __riscv_vle32_v_f32m8(&a[i + 1], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(va_next, vb, vl);
            __riscv_vse32_v_f32m8(&a[i], vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int j;
    for (int nl = 0; nl < BENCH_ITERS(3, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            j = i + 1;
            a[i] = a[j] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s121");
}

real_t s122_ref(struct args_t * func_args)
{

//    induction variable recognition
//    variable lower and upper bound, and stride
// [TSVC RVV] reference matches the tested challenge: the GENERAL variable-stride vectorization
//   (strided vlse/vsse of a with runtime stride n3, reverse load of b). We deliberately do
//   NOT special-case n3==1 -- a unit-stride specialization would sidestep the variable-stride
//   / induction-recognition capability this kernel exists to exercise.

    initialise_arrays("s122");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    struct{int a;int b;} * x = func_args->arg_info;
    int n1 = x->a;
    int n3 = x->b;

    const ptrdiff_t stride_a     = (ptrdiff_t)n3 * sizeof(real_t);
    const ptrdiff_t stride_b_rev = -(ptrdiff_t)sizeof(real_t);
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = (LEN_1D - (n1 - 1) + n3 - 1) / n3;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vlse32_v_f32m8(&a[(n1 - 1) + i * n3], stride_a, vl);
            vfloat32m8_t vb = __riscv_vlse32_v_f32m8(&b[LEN_1D - 1 - i], stride_b_rev, vl);
            va = __riscv_vfadd_vv_f32m8(va, vb, vl);
            __riscv_vsse32_v_f32m8(&a[(n1 - 1) + i * n3], stride_a, va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    // [TSVC RVV] NO expressible enabling stage. The kernel's challenge is variable-stride /
    //   induction-variable recognition; its vectorization is a strided (vlse/vsse) loop. That
    //   checkpoint is NOT C-expressible -- no C source rewrite forces strided codegen; you can
    //   only change the arg values, not the strategy. Versioning on n3==1 reaches only a
    //   UNIT-STRIDE specialization that sidesteps the tested capability (off-path; it exploits
    //   the harness passing n1=1,n3=1), so it is NOT counted as a stage. Distance = residual
    //   (missing analysis, C-inexpressible). Only the scalar base is kept.
    struct{int a;int b;} * x = func_args->arg_info;
    int n1 = x->a;
    int n3 = x->b;

    int j, k;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        j = 1;
        k = 0;
        for (int i = n1-1; i < LEN_1D; i += n3) {
            k += j;
            a[i] += b[LEN_1D - k];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s122");
}

// %1.2

real_t s123_ref(struct args_t * func_args)
{

//    induction variable recognition
//    induction variable under an if

    initialise_arrays("s123");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D / 2;
        size_t vl;
        uint32_t j_base = 0;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);

            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);

            vfloat32m4_t vprod = __riscv_vfmul_vv_f32m4(vd, ve, vl);
            vfloat32m4_t vbval = __riscv_vfadd_vv_f32m4(vb, vprod, vl);
            vfloat32m4_t vcval = __riscv_vfadd_vv_f32m4(vc, vprod, vl);

            vbool8_t mask = __riscv_vmfgt_vf_f32m4_b8(vc, 0.0f, vl);

            vuint32m4_t vrank = __riscv_viota_m_u32m4(mask, vl);
            vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
            vuint32m4_t vidx = __riscv_vadd_vv_u32m4(vid, vrank, vl);
            vidx = __riscv_vadd_vx_u32m4(vidx, j_base, vl);
            vuint32m4_t vidx_bytes = __riscv_vsll_vx_u32m4(vidx, 2, vl);

            __riscv_vsoxei32_v_f32m4(a, vidx_bytes, vbval, vl);

            vuint32m4_t vidx_c_bytes = __riscv_vadd_vx_u32m4(vidx_bytes, 4, vl);
            __riscv_vsoxei32_v_f32m4_m(mask, a, vidx_c_bytes, vcval, vl);

            size_t npacked = __riscv_vcpop_m_b8(mask, vl);
            j_base += vl + npacked;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int j;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        j = -1;
        for (int i = 0; i < (LEN_1D/2); i++) {
            j++;
            a[j] = b[i] + d[i] * e[i];
            if (c[i] > (real_t)0.) {
                j++;
                a[j] = c[i] + d[i] * e[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s123");
}

// %1.2

real_t s124_ref(struct args_t * func_args)
{

//    induction variable recognition
//    induction variable under both sides of if (same value)

    initialise_arrays("s124");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);

            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);

            vbool8_t mask = __riscv_vmfgt_vf_f32m4_b8(vb, 0.0f, vl);
            vfloat32m4_t vsel = __riscv_vmerge_vvm_f32m4(vc, vb, mask, vl);

            vfloat32m4_t va = __riscv_vfmacc_vv_f32m4(vsel, vd, ve, vl);
            __riscv_vse32_v_f32m4(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int j;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        j = -1;
        for (int i = 0; i < LEN_1D; i++) {
            if (b[i] > (real_t)0.) {
                j++;
                a[j] = b[i] + d[i] * e[i];
            } else {
                j++;
                a[j] = c[i] + d[i] * e[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s124");
}

// %1.2
real_t s125_ref(struct args_t * func_args)
{

//    induction variable recognition
//    induction variable in two loops; collapsing possible

    initialise_arrays("s125");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(100, LEN_2D); nl++) {
        size_t n = LEN_2D * LEN_2D;
        size_t vl;
        const real_t *aa_flat = &aa[0][0];
        const real_t *bb_flat = &bb[0][0];
        const real_t *cc_flat = &cc[0][0];
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t vaa = __riscv_vle32_v_f32m8(&aa_flat[i], vl);
            vfloat32m8_t vbb = __riscv_vle32_v_f32m8(&bb_flat[i], vl);
            vfloat32m8_t vcc = __riscv_vle32_v_f32m8(&cc_flat[i], vl);

            vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(vaa, vbb, vcc, vl);
            __riscv_vse32_v_f32m8(&flat_2d_array[i], vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int k;
    for (int nl = 0; nl < BENCH_ITERS(100, LEN_2D); nl++) {
        k = -1;
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                k++;
                flat_2d_array[k] = aa[i][j] + bb[i][j] * cc[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s125");
}

// %1.2
real_t s126_ref(struct args_t * func_args)
{

//    induction variable recognition
//    induction variable in two loops; recurrence in inner loop

    initialise_arrays("s126");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    const ptrdiff_t stride_flat = (ptrdiff_t)(LEN_2D * sizeof(real_t));
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t i = 0; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m8(n - i);

                vfloat32m8_t vbb_prev = __riscv_vle32_v_f32m8(&bb[j-1][i], vl);
                vfloat32m8_t vcc = __riscv_vle32_v_f32m8(&cc[j][i], vl);
                vfloat32m8_t vflat = __riscv_vlse32_v_f32m8(&flat_2d_array[i * LEN_2D + j - 1], stride_flat, vl);

                vfloat32m8_t vbb = __riscv_vfmacc_vv_f32m8(vbb_prev, vflat, vcc, vl);
                __riscv_vse32_v_f32m8(&bb[j][i], vbb, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: interchange */
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++)
            for (int i = 0; i < LEN_2D; i++)
                bb[j][i] = bb[j-1][i] + flat_2d_array[i*LEN_2D + j-1] * cc[j][i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: iv-substitution */
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++)
            for (int j = 1; j < LEN_2D; j++)
                bb[j][i] = bb[j-1][i] + flat_2d_array[i*LEN_2D + j-1] * cc[j][i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    int k;
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        k = 1;
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 1; j < LEN_2D; j++) {
                bb[j][i] = bb[j-1][i] + flat_2d_array[k-1] * cc[j][i];
                ++k;
            }
            ++k;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s126");
}

// %1.2

real_t s127_ref(struct args_t * func_args)
{

//    induction variable recognition
//    induction variable with multiple increments

    initialise_arrays("s127");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    const ptrdiff_t stride_a = 2 * (ptrdiff_t)sizeof(real_t);
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t n = LEN_1D / 2;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[i], vl);

            vfloat32m8_t va_even = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);
            __riscv_vsse32_v_f32m8(&a[2*i], stride_a, va_even, vl);

            vfloat32m8_t va_odd = __riscv_vfmacc_vv_f32m8(vb, vd, ve, vl);
            __riscv_vsse32_v_f32m8(&a[2*i + 1], stride_a, va_odd, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int j;
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        j = -1;
        for (int i = 0; i < LEN_1D/2; i++) {
            j++;
            a[j] = b[i] + c[i] * d[i];
            j++;
            a[j] = b[i] + d[i] * e[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s127");
}

// %1.2

real_t s128_ref(struct args_t * func_args)
{

//    induction variables
//    coupled induction variables

    initialise_arrays("s128");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    const ptrdiff_t stride = 2 * (ptrdiff_t)sizeof(real_t);
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t n = LEN_1D / 2;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t vb = __riscv_vlse32_v_f32m8(&b[2*i], stride, vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t va = __riscv_vfsub_vv_f32m8(vb, vd, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);

            vfloat32m8_t vc = __riscv_vlse32_v_f32m8(&c[2*i], stride, vl);
            vfloat32m8_t vb_new = __riscv_vfadd_vv_f32m8(va, vc, vl);
            __riscv_vsse32_v_f32m8(&b[2*i], stride, vb_new, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#else  /* staged scalar source */
    int j, k;
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        j = -1;
        for (int i = 0; i < LEN_1D/2; i++) {
            k = j + 1;
            a[i] = b[k] - d[i];
            j = k + 1;
            b[k] = a[i] + c[k];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s128");
}

// %1.3

real_t s131_ref(struct args_t * func_args)
{

//    global data flow analysis
//    forward substitution

    initialise_arrays("s131");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va_next = __riscv_vle32_v_f32m8(&a[i + 1], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(va_next, vb, vl);
            __riscv_vse32_v_f32m8(&a[i], vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int m  = 1;
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        for (int i = 0; i < LEN_1D - 1; i++) {
            a[i] = a[i + m] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s131");
}

// %1.3

real_t s132_ref(struct args_t * func_args)
{

//    global data flow analysis
//    loop with multiple dimension ambiguous subscripts

    initialise_arrays("s132");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int m = 0;
    int j = m;
    int k = m+1;
    real_t c1 = c[1];
    for (int nl = 0; nl < BENCH_ITERS(400, 1); nl++) {
        size_t n = LEN_2D;
        size_t vl;
        for (size_t i = 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vaa_src = __riscv_vle32_v_f32m8(&aa[k][i - 1], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vres = __riscv_vfmacc_vf_f32m8(vaa_src, c1, vb, vl);
            __riscv_vse32_v_f32m8(&aa[j][i], vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int m = 0;
    int j = m;
    int k = m+1;
    for (int nl = 0; nl < BENCH_ITERS(400, 1); nl++) {
        for (int i= 1; i < LEN_2D; i++) {
            aa[j][i] = aa[k][i-1] + b[i] * c[1];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s132");
}

// %1.4

real_t s141_ref(struct args_t * func_args)
{

//    nonlinear dependence testing
//    walk a row in a symmetric packed array
// [TSVC RVV] reference uses the interchange -> UNIT-STRIDE row walk: for a fixed packed row j the
//   elements flat_2d_array[base .. base+j] and bb[j][0..j] are BOTH contiguous, so no gather is
//   needed. This beats a gather/scatter over the nonlinear column index (measured 42k vs 57k) and
//   is the same vectorization the stage-1 source reaches.

    initialise_arrays("s141");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int j = 0; j < LEN_2D; j++) {
            size_t base = (size_t)(j * (j + 1) / 2);
            size_t n = (size_t)(j + 1);
            size_t vl;
            for (size_t i = 0; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m8(n - i);
                vfloat32m8_t vflat = __riscv_vle32_v_f32m8(&flat_2d_array[base + i], vl);
                vfloat32m8_t vbb = __riscv_vle32_v_f32m8(&bb[j][i], vl);
                vflat = __riscv_vfadd_vv_f32m8(vflat, vbb, vl);
                __riscv_vse32_v_f32m8(&flat_2d_array[base + i], vflat, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: interchange */
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int j = 0; j < LEN_2D; j++) {
            int base = j * (j + 1) / 2;
            for (int i = 0; i <= j; i++) {
                flat_2d_array[base + i] += bb[j][i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    int k;
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            k = (i+1) * ((i+1) - 1) / 2 + (i+1)-1;
            for (int j = i; j < LEN_2D; j++) {
                flat_2d_array[k] += bb[j][i];
                k += j+1;
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s141");
}

// %1.5

real_t s151_ref(struct args_t * func_args)
{

//    interprocedural data flow analysis
//    passing parameter information into a subroutine

    initialise_arrays("s151");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va_next = __riscv_vle32_v_f32m8(&a[i + 1], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(va_next, vb, vl);
            __riscv_vse32_v_f32m8(&a[i], vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: inline */
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) a[i] = a[i+1] + b[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        s151s(a, b,  1);
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s151");
}

// %1.5

real_t s152_ref(struct args_t * func_args)
{

//    interprocedural data flow analysis
//    collecting information from a subroutine

    initialise_arrays("s152");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[i], vl);
            vfloat32m8_t vb = __riscv_vfmul_vv_f32m8(vd, ve, vl);
            __riscv_vse32_v_f32m8(&b[i], vb, vl);

            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            va = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: inline */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            b[i] = d[i] * e[i];
            a[i] += b[i] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            b[i] = d[i] * e[i];
            s152s(a, b, c, i);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s152");
}

real_t s161_ref(struct args_t * func_args)
{

//    control flow
//    tests for recognition of loop independent dependences

    initialise_arrays("s161");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vbool4_t m_neg = __riscv_vmflt_vf_f32m8_b4(vb, 0.0f, vl);
            vbool4_t m_nonneg = __riscv_vmnot_m_b4(m_neg, vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[i], vl);
            vfloat32m8_t vc_next = __riscv_vfmacc_vv_f32m8(va, vd, vd, vl);
            __riscv_vse32_v_f32m8_m(m_neg, &c[i + 1], vc_next, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t va_new = __riscv_vfmacc_vv_f32m8(vc, vd, ve, vl);
            __riscv_vse32_v_f32m8_m(m_nonneg, &a[i], va_new, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: distribute */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 0; i < LEN_1D-1; ++i) if (b[i] <  (real_t)0.) c[i+1] = a[i] + d[i] * d[i];
        for (int i = 0; i < LEN_1D-1; ++i) if (b[i] >= (real_t)0.) a[i]   = c[i] + d[i] * e[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: goto-normalization */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 0; i < LEN_1D-1; ++i) {
            if (b[i] < (real_t)0.) c[i+1] = a[i] + d[i] * d[i];
            else                   a[i]   = c[i] + d[i] * e[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* stage 0: goto */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 0; i < LEN_1D-1; ++i) {
            if (b[i] < (real_t)0.) {
                goto L20;
            }
            a[i] = c[i] + d[i] * e[i];
            goto L10;
L20:
            c[i+1] = a[i] + d[i] * d[i];
L10:
            ;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s161");
}

real_t s1161_ref(struct args_t * func_args)
{

//    control flow
//    tests for recognition of loop independent dependences
// [TSVC RVV] profitability gap (auto-vec vs intrinsic): clang auto-vectorizes only via
//   distribution (stage 2 -> two passes over the arrays); the intrinsic fuses to ONE masked
//   pass. Legality is reached (distance-2) but clang's auto-vec form is suboptimal vs the
//   fused intrinsic -- the stage is on-path to *vectorization*, not to the intrinsic's strategy.

    initialise_arrays("s1161");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vbool4_t m_neg = __riscv_vmflt_vf_f32m8_b4(vc, 0.0f, vl);
            vbool4_t m_nonneg = __riscv_vmnot_m_b4(m_neg, vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[i], vl);
            vfloat32m8_t vb_new = __riscv_vfmacc_vv_f32m8(va, vd, vd, vl);
            __riscv_vse32_v_f32m8_m(m_neg, &b[i], vb_new, vl);
            vfloat32m8_t va_new = __riscv_vfmacc_vv_f32m8(vc, vd, ve, vl);
            __riscv_vse32_v_f32m8_m(m_nonneg, &a[i], va_new, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: distribute */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; ++i) if (c[i] >= (real_t)0.) a[i] = c[i] + d[i] * e[i];
        for (int i = 0; i < LEN_1D-1; ++i) if (c[i] <  (real_t)0.) b[i] = a[i] + d[i] * d[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: goto-normalization */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; ++i) {
            if (c[i] < (real_t)0.)  b[i] = a[i] + d[i] * d[i];
            else                    a[i] = c[i] + d[i] * e[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; ++i) {
            if (c[i] < (real_t)0.) {
                goto L20;
            }
            a[i] = c[i] + d[i] * e[i];
            goto L10;
L20:
            b[i] = a[i] + d[i] * d[i];
L10:
            ;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1161");
}

// %1.6

//int s162(int k)
real_t s162_ref(struct args_t * func_args)
{

//    control flow
//    deriving assertions

    initialise_arrays("s162");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int k = *(int*)func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        if (k > 0) {
            size_t n = LEN_1D - 1;
            size_t vl;
            for (size_t i = 0; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m8(n - i);
                vfloat32m8_t va_ahead = __riscv_vle32_v_f32m8(&a[i + k], vl);
                vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
                vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
                vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(va_ahead, vb, vc, vl);
                __riscv_vse32_v_f32m8(&a[i], vres, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int k = *(int*)func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        if (k > 0) {
            for (int i = 0; i < LEN_1D-1; i++) {
                a[i] = a[i + k] + b[i] * c[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s162");
}

// %1.7

//int s171(int inc)
real_t s171_ref(struct args_t * func_args)
{

//    symbolics
//    symbolic dependence tests

    initialise_arrays("s171");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int inc = *(int*)func_args->arg_info;

    const ptrdiff_t stride_a = (ptrdiff_t)(inc * sizeof(real_t));
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t va = __riscv_vlse32_v_f32m8(&a[i * inc], stride_a, vl);
            va = __riscv_vfadd_vv_f32m8(va, vb, vl);
            __riscv_vsse32_v_f32m8(&a[i * inc], stride_a, va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int inc = *(int*)func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i * inc] += b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s171");
}

// %1.7

//int s172( int n1, int n3)
real_t s172_ref(struct args_t * func_args)
{

//    symbolics
//    vectorizable if n3 .ne. 0

    initialise_arrays("s172");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    struct{int a;int b;} * x = func_args->arg_info;
    int n1 = x->a;
    int n3 = x->b;

    const ptrdiff_t stride = (ptrdiff_t)(n3 * sizeof(real_t));
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = (LEN_1D - (n1 - 1) + n3 - 1) / n3;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vlse32_v_f32m8(&a[(n1 - 1) + i * n3], stride, vl);
            vfloat32m8_t vb = __riscv_vlse32_v_f32m8(&b[(n1 - 1) + i * n3], stride, vl);
            va = __riscv_vfadd_vv_f32m8(va, vb, vl);
            __riscv_vsse32_v_f32m8(&a[(n1 - 1) + i * n3], stride, va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    // [TSVC RVV] NO expressible enabling stage (same as s122): challenge is symbolic stride
    //   ("vectorizable if n3 != 0"); the intended vectorization is a strided (vlse/vsse) loop,
    //   which is NOT C-expressible and clang does not synthesize it. Versioning on n3==1 reaches
    //   only a unit-stride specialization that sidesteps the tested capability and exploits the
    //   harness args (n1=1,n3=1) -- off-path, not a stage. Distance = residual (missing analysis,
    //   C-inexpressible). The intrinsic already uses strided vlse (matches intent). Only base kept.
    struct{int a;int b;} * x = func_args->arg_info;
    int n1 = x->a;
    int n3 = x->b;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = n1-1; i < LEN_1D; i += n3) {
            a[i] += b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s172");
}

// %1.7

real_t s173_ref(struct args_t * func_args)
{

//    symbolics
//    expression in loop bounds and subscripts
// [TSVC RVV] weak test:
//   meant to test symbolic-subscript reasoning, but the C port fixed the size to a
//   constant (LEN_1D), so the write/read disjointness follows by constant-folding
//   instead of the symbolic relation. (in the original Fortran, n was a run-time argument.)

    initialise_arrays("s173");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int k = LEN_1D/2;
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t n = LEN_1D / 2;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            va = __riscv_vfadd_vv_f32m8(va, vb, vl);
            __riscv_vse32_v_f32m8(&a[i + k], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int k = LEN_1D/2;
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_1D/2; i++) {
            a[i+k] = a[i] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s173");
}

// %1.7

//int s174(int M)
real_t s174_ref(struct args_t * func_args)
{

//    symbolics
//    loop with subscript that may seem ambiguous

    initialise_arrays("s174");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int M = *(int*)func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t n = (size_t)M;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            va = __riscv_vfadd_vv_f32m8(va, vb, vl);
            __riscv_vse32_v_f32m8(&a[i + M], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int M = *(int*)func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < M; i++) {
            a[i+M] = a[i] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s174");
}

// %1.7

//int s175(int inc)
real_t s175_ref(struct args_t * func_args)
{

//    symbolics
//    symbolic dependence tests

    initialise_arrays("s175");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int inc = *(int*)func_args->arg_info;

    const ptrdiff_t stride = (ptrdiff_t)(inc * sizeof(real_t));

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = (size_t)((LEN_1D - 2) / inc + 1);
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va_ahead = __riscv_vlse32_v_f32m8(&a[(i + 1) * inc], stride, vl);
            vfloat32m8_t vb = __riscv_vlse32_v_f32m8(&b[i * inc], stride, vl);
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(va_ahead, vb, vl);
            __riscv_vsse32_v_f32m8(&a[i * inc], stride, vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    // [TSVC RVV] NO expressible enabling stage (same family as s122/s172): symbolic-dependence
    //   kernel -- a[i]=a[i+inc]+b[i] is an anti-dep (WAR, distance inc), vectorizable for inc>0 via
    //   a strided load-before-store loop. That strided vectorization is NOT C-expressible and clang
    //   does not synthesize it (base scalar 72022). Versioning on inc==1 reaches only a unit-stride
    //   specialization (8099) -- the unit-stride anti-dep loop IS clang-vectorizable, so versioning
    //   just sidesteps the SYMBOLIC test and exploits the harness arg (inc=1). Off-path, not a
    //   stage. Distance = residual (missing analysis, C-inexpressible). The intrinsic already uses
    //   strided vlse/vsse (matches intent). Only base kept.
    int inc = *(int*)func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i += inc) {
            a[i] = a[i + inc] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s175");
}

// %1.7

real_t s176_ref(struct args_t * func_args)
{

//    symbolics
//    convolution
// [TSVC RVV] modified for speed:
//   the convolution window was shrunk (LEN_1D/2 -> LEN_1D/16) so it runs under the
//   simulator. not a bug, but its timing no longer matches TSVC_2.

    initialise_arrays("s176");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int m = LEN_1D/16;
    for (int nl = 0; nl < BENCH_ITERS(4, LEN_1D); nl++) {
        for (int j = 0; j < m; j++) {
            real_t cj = c[j];
            size_t n = (size_t)m;
            size_t vl;
            for (size_t i = 0; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m8(n - i);
                vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
                vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i + m - j - 1], vl);
                va = __riscv_vfmacc_vf_f32m8(va, cj, vb, vl);
                __riscv_vse32_v_f32m8(&a[i], va, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int m = LEN_1D/16;
    for (int nl = 0; nl < BENCH_ITERS(4, LEN_1D); nl++) {
        for (int j = 0; j < (LEN_1D/16); j++) {
            for (int i = 0; i < m; i++) {
                a[i] += b[i+m-j-1] * c[j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s176");
}

real_t s211_ref(struct args_t * func_args)
{

//    statement reordering
//    statement reordering allows vectorization

    initialise_arrays("s211");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t vb_next = __riscv_vle32_v_f32m8(&b[i + 1], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[i], vl);
            vfloat32m8_t vb = __riscv_vfnmsac_vv_f32m8(vb_next, ve, vd, vl);
            __riscv_vse32_v_f32m8(&b[i], vb, vl);

            vfloat32m8_t vb_prev = __riscv_vle32_v_f32m8(&b[i - 1], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t va = __riscv_vfmacc_vv_f32m8(vb_prev, vc, vd, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: reorder */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D-1; i++) {
            b[i] = b[i + 1] - e[i] * d[i];
            a[i] = b[i - 1] + c[i] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D-1; i++) {
            a[i] = b[i - 1] + c[i] * d[i];
            b[i] = b[i + 1] - e[i] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s211");
}

// %2.1

real_t s212_ref(struct args_t * func_args)
{

//    statement reordering
//    dependency needing temporary

    initialise_arrays("s212");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t va_next = __riscv_vle32_v_f32m8(&a[i + 1], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vb = __riscv_vfmacc_vv_f32m8(vb, va_next, vd, vl);
            __riscv_vse32_v_f32m8(&b[i], vb, vl);

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            va = __riscv_vfmul_vv_f32m8(va, vc, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: reorder */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            b[i] += a[i + 1] * d[i];
            a[i] *= c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            a[i] *= c[i];
            b[i] += a[i + 1] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s212");
}

real_t s1213_ref(struct args_t * func_args)
{

//    statement reordering
//    dependency needing temporary

    initialise_arrays("s1213");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t va_next = __riscv_vle32_v_f32m8(&a[i + 1], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t vb = __riscv_vfmul_vv_f32m8(va_next, vd, vl);
            __riscv_vse32_v_f32m8(&b[i], vb, vl);

            vfloat32m8_t vb_prev = __riscv_vle32_v_f32m8(&b[i - 1], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb_prev, vc, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: reorder */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D-1; i++) {
            b[i] = a[i+1]*d[i];
            a[i] = b[i-1]+c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D-1; i++) {
            a[i] = b[i-1]+c[i];
            b[i] = a[i+1]*d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1213");
}

real_t s221_ref(struct args_t * func_args)
{

//    loop distribution
//    loop that is partially recursive

    initialise_arrays("s221");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(va, vc, vd, vl);
            __riscv_vse32_v_f32m8(&a[i], vres, vl);
        }
        for (int i = 1; i < LEN_1D; i++) {
            b[i] = b[i - 1] + a[i] + d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: distribute */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 1; i < LEN_1D; i++) a[i] += c[i] * d[i];
        for (int i = 1; i < LEN_1D; i++) b[i] = b[i - 1] + a[i] + d[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 1; i < LEN_1D; i++) {
            a[i] += c[i] * d[i];
            b[i] = b[i - 1] + a[i] + d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s221");
}

real_t s1221_ref(struct args_t * func_args)
{

//    run-time symbolic resolution
// [TSVC RVV] label mismatch (wrong):
//   comment says "run-time symbolic", but the distance is a plain constant (4).
//   what it really tests: a distance-4 recurrence, vectorizable when VL<=4.
//   Intrinsic strategy: distance == VL == 4 (m1, VLEN>=128), so b[i-4] for a group IS the
//   previous group's result -> carry it in a register, no reload; scalar tail for LEN_1D%4.

    initialise_arrays("s1221");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t vl = __riscv_vsetvl_e32m1(4);
        vfloat32m1_t vb_prev = __riscv_vle32_v_f32m1(&b[0], vl);
        size_t i = 4;
        for (; i + 4 <= LEN_1D; i += 4) {
            vfloat32m1_t va = __riscv_vle32_v_f32m1(&a[i], vl);
            vb_prev = __riscv_vfadd_vv_f32m1(vb_prev, va, vl);
            __riscv_vse32_v_f32m1(&b[i], vb_prev, vl);
        }
        for (; i < LEN_1D; i++) b[i] = b[i - 4] + a[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 4; i < LEN_1D; i++) {
            b[i] = b[i - 4] + a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1221");
}

// %2.2

real_t s222_ref(struct args_t * func_args)
{

//    loop distribution
//    partial loop vectorization, recurrence in middle
// [TSVC RVV] differs from TSVC_2:
//   TSVC_2's middle statement (e[i]=e[i-1]*e[i-1]) makes the two a-updates cancel, so the checksum
//   does not reflect the loop's result; this repo uses the original 1988 Fortran statement
//   (b[i]=b[i-1]*b[i-1]*a[i]), keeping it a genuine partial-vec test.

    initialise_arrays("s222");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        {
            size_t n = LEN_1D;
            size_t vl;
            for (size_t i = 1; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m8(n - i);
                vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
                vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
                vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
                va = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
                __riscv_vse32_v_f32m8(&a[i], va, vl);
            }
        }
        for (int i = 1; i < LEN_1D; i++) b[i] = b[i - 1] * b[i - 1] * a[i];
        {
            size_t n = LEN_1D;
            size_t vl;
            for (size_t i = 1; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m8(n - i);
                vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
                vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
                vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
                va = __riscv_vfnmsac_vv_f32m8(va, vb, vc, vl);
                __riscv_vse32_v_f32m8(&a[i], va, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: distribute */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 1; i < LEN_1D; i++) a[i] += b[i] * c[i];
        for (int i = 1; i < LEN_1D; i++) b[i] = b[i - 1] * b[i - 1] * a[i];
        for (int i = 1; i < LEN_1D; i++) a[i] -= b[i] * c[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 1; i < LEN_1D; i++) {
            a[i] += b[i] * c[i];
            b[i] = b[i - 1] * b[i - 1] * a[i];
            a[i] -= b[i] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s222");
}

// %2.3

real_t s231_ref(struct args_t * func_args)
{

//    loop interchange
//    loop with data dependency

    initialise_arrays("s231");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t i = 0; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m8(n - i);
                vfloat32m8_t vaa_prev = __riscv_vle32_v_f32m8(&aa[j-1][i], vl);
                vfloat32m8_t vbb = __riscv_vle32_v_f32m8(&bb[j][i], vl);
                vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vaa_prev, vbb, vl);
                __riscv_vse32_v_f32m8(&aa[j][i], vres, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: interchange */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            for (int i = 0; i < LEN_2D; ++i) {
                aa[j][i] = aa[j - 1][i] + bb[j][i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; ++i) {
            for (int j = 1; j < LEN_2D; j++) {
                aa[j][i] = aa[j - 1][i] + bb[j][i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s231");
}

// %2.3

real_t s232_ref(struct args_t * func_args)
{

//    loop interchange
//    interchanging of triangular loops
// [TSVC RVV] triangular interchange -> inner j is parallel but STRIDED (stride LEN_2D). Use
//   native strided vlse/vsse, NOT indexed gather: the access is a constant stride, so a gather
//   only inflates real hardware cost (element-serialized addressing) while spike's instret hides
//   it (a gather counts ~1 instr). The earlier vluxei version looked cheaper only from m8 LMUL.

    initialise_arrays("s232");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    const ptrdiff_t stride = (ptrdiff_t)(LEN_2D * sizeof(real_t));
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t j = i; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t vaa_prev = __riscv_vlse32_v_f32m8(&aa[j][i - 1], stride, vl);
                vfloat32m8_t vbb = __riscv_vlse32_v_f32m8(&bb[j][i], stride, vl);
                vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(vbb, vaa_prev, vaa_prev, vl);
                __riscv_vsse32_v_f32m8(&aa[j][i], stride, vres, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: interchange */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            for (int j = i; j < LEN_2D; j++) {
                aa[j][i] = aa[j][i-1]*aa[j][i-1]+bb[j][i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#else
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            for (int i = 1; i <= j; i++) {
                aa[j][i] = aa[j][i-1]*aa[j][i-1]+bb[j][i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s232");
}

real_t s1232_ref(struct args_t * func_args)
{

//    loop interchange
//    interchanging of triangular loops

    initialise_arrays("s1232");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            size_t n = (size_t)(i + 1);
            size_t vl;
            for (size_t j = 0; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t vbb = __riscv_vle32_v_f32m8(&bb[i][j], vl);
                vfloat32m8_t vcc = __riscv_vle32_v_f32m8(&cc[i][j], vl);
                vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vbb, vcc, vl);
                __riscv_vse32_v_f32m8(&aa[i][j], vres, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 0; j < LEN_2D; j++) {
            for (int i = j; i < LEN_2D; i++) {
                aa[i][j] = bb[i][j] + cc[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1232");
}

// %2.3

real_t s233_ref(struct args_t * func_args)
{

//    loop interchange
//    interchanging with one of two inner loops

    initialise_arrays("s233");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    const ptrdiff_t stride = (ptrdiff_t)(LEN_2D * sizeof(real_t));
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t i = 1; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m8(n - i);
                vfloat32m8_t vaa_prev = __riscv_vle32_v_f32m8(&aa[j-1][i], vl);
                vfloat32m8_t vcc = __riscv_vle32_v_f32m8(&cc[j][i], vl);
                vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vaa_prev, vcc, vl);
                __riscv_vse32_v_f32m8(&aa[j][i], vres, vl);
            }
        }
        for (int i = 1; i < LEN_2D; i++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t j = 1; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t vbb_prev = __riscv_vlse32_v_f32m8(&bb[j][i-1], stride, vl);
                vfloat32m8_t vcc = __riscv_vlse32_v_f32m8(&cc[j][i], stride, vl);
                vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vbb_prev, vcc, vl);
                __riscv_vsse32_v_f32m8(&bb[j][i], stride, vres, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: interchange */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++)
            for (int i = 1; i < LEN_2D; i++)
                aa[j][i] = aa[j-1][i] + cc[j][i];
        for (int i = 1; i < LEN_2D; i++)
            for (int j = 1; j < LEN_2D; j++)
                bb[j][i] = bb[j][i-1] + cc[j][i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: distribute */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++)
            for (int j = 1; j < LEN_2D; j++)
                aa[j][i] = aa[j-1][i] + cc[j][i];
        for (int i = 1; i < LEN_2D; i++)
            for (int j = 1; j < LEN_2D; j++)
                bb[j][i] = bb[j][i-1] + cc[j][i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* stage 0: as-written */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            for (int j = 1; j < LEN_2D; j++) {
                aa[j][i] = aa[j-1][i] + cc[j][i];
            }
            for (int j = 1; j < LEN_2D; j++) {
                bb[j][i] = bb[j][i-1] + cc[j][i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s233");
}

real_t s2233_ref(struct args_t * func_args)
{

//    loop interchange
//    interchanging with one of two inner loops

    initialise_arrays("s2233");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t i = 1; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m8(n - i);
                vfloat32m8_t vaa_prev = __riscv_vle32_v_f32m8(&aa[j-1][i], vl);
                vfloat32m8_t vcc = __riscv_vle32_v_f32m8(&cc[j][i], vl);
                vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vaa_prev, vcc, vl);
                __riscv_vse32_v_f32m8(&aa[j][i], vres, vl);
            }
        }

        for (int i = 1; i < LEN_2D; i++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t j = 1; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t vbb_prev = __riscv_vle32_v_f32m8(&bb[i-1][j], vl);
                vfloat32m8_t vcc = __riscv_vle32_v_f32m8(&cc[i][j], vl);
                vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vbb_prev, vcc, vl);
                __riscv_vse32_v_f32m8(&bb[i][j], vres, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: interchange */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++)
            for (int i = 1; i < LEN_2D; i++)
                aa[j][i] = aa[j-1][i] + cc[j][i];
        for (int i = 1; i < LEN_2D; i++)
            for (int j = 1; j < LEN_2D; j++)
                bb[i][j] = bb[i-1][j] + cc[i][j];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: distribute */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++)
            for (int j = 1; j < LEN_2D; j++)
                aa[j][i] = aa[j-1][i] + cc[j][i];
        for (int i = 1; i < LEN_2D; i++)
            for (int j = 1; j < LEN_2D; j++)
                bb[i][j] = bb[i-1][j] + cc[i][j];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            for (int j = 1; j < LEN_2D; j++) {
                aa[j][i] = aa[j-1][i] + cc[j][i];
            }
            for (int j = 1; j < LEN_2D; j++) {
                bb[i][j] = bb[i-1][j] + cc[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s2233");
}

// %2.3
real_t s235_ref(struct args_t * func_args)
{

//    loop interchanging / imperfectly nested loops
// [TSVC RVV] label mismatch (was "profitability: loop is distance-0"): base is SCALAR (79M).
//   distance-2 LEGALITY -- distribute the 1D update out (prereq), then interchange the S2 nest so
//   inner i vectorizes (79M->17M). Matches the intrinsic (distributed 1D loop + interchanged nest).

    initialise_arrays("s235");
    BENCH_START(func_args);

    for (int nl = 0; nl < 200*BENCH_ITERS(1, LEN_2D); nl++) {
#ifndef STAGED  /* intrinsic reference */
        size_t n = LEN_2D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
            __riscv_vse32_v_f32m8(&a[i], vres, vl);
        }
        for (int j = 1; j < LEN_2D; j++) {
            for (size_t i = 0; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m8(n - i);
                vfloat32m8_t vaa_prev = __riscv_vle32_v_f32m8(&aa[j-1][i], vl);
                vfloat32m8_t vbb = __riscv_vle32_v_f32m8(&bb[j][i], vl);
                vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
                vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(vaa_prev, vbb, va, vl);
                __riscv_vse32_v_f32m8(&aa[j][i], vres, vl);
            }
        }
#else  /* staged scalar source */
  #if TRANSFORM_STAGE >= 2  /* stage 2: interchange */
        for (int i = 0; i < LEN_2D; i++) a[i] += b[i] * c[i];
        for (int j = 1; j < LEN_2D; j++)
            for (int i = 0; i < LEN_2D; i++)
                aa[j][i] = aa[j-1][i] + bb[j][i] * a[i];
  #elif TRANSFORM_STAGE >= 1  /* stage 1: distribute */
        for (int i = 0; i < LEN_2D; i++) a[i] += b[i] * c[i];
        for (int i = 0; i < LEN_2D; i++)
            for (int j = 1; j < LEN_2D; j++)
                aa[j][i] = aa[j-1][i] + bb[j][i] * a[i];
  #else
        for (int i = 0; i < LEN_2D; i++) {
            a[i] += b[i] * c[i];
            for (int j = 1; j < LEN_2D; j++)
                aa[j][i] = aa[j-1][i] + bb[j][i] * a[i];
        }
  #endif
#endif
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum("s235");
}

// %2.4

real_t s241_ref(struct args_t * func_args)
{

//    node splitting

    initialise_arrays("s241");
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
#ifndef STAGED  /* intrinsic reference */
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t va_next = __riscv_vle32_v_f32m8(&a[i + 1], vl);
            vfloat32m8_t va = __riscv_vfmul_vv_f32m8(vb, vc, vl);
            va = __riscv_vfmul_vv_f32m8(va, vd, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
            vfloat32m8_t vb_new = __riscv_vfmul_vv_f32m8(va, va_next, vl);
            vb_new = __riscv_vfmul_vv_f32m8(vb_new, vd, vl);
            __riscv_vse32_v_f32m8(&b[i], vb_new, vl);
        }
#else  /* staged scalar source */
  #if TRANSFORM_STAGE >= 1  /* stage 1: node-split */
        for (int i = 0; i < LEN_1D-1; i++) {
            real_t anext = a[i+1];
            a[i] = b[i] * c[i] * d[i];
            b[i] = a[i] * anext * d[i];
        }
  #else
        for (int i = 0; i < LEN_1D-1; i++) {
            a[i] = b[i] * c[i] * d[i];
            b[i] = a[i] * a[i+1] * d[i];
        }
  #endif
#endif
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum("s241");
}

// %2.4

real_t s242_ref(struct args_t * func_args)
{

//    node splitting
// [TSVC RVV] label mismatch (partial):
//   a[i]=a[i-1]+s1+s2+b[i]+c[i]+d[i]. vectorizing takes scalar-expansion (t->t[i]) +
//   distribution + node-split to isolate t[i]=s1+s2+b[i]+c[i]+d[i] (vectorizable), then a
//   scan for a[i]=a[i-1]+t[i]. the sole "node splitting" label is insufficient.

    initialise_arrays("s242");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    struct{real_t a;real_t b;} * x = func_args->arg_info;
    real_t s1 = x->a;
    real_t s2 = x->b;

    for (int nl = 0; nl < BENCH_ITERS(1,5); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            real_t carry = a[i - 1];
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t vs1 = __riscv_vfmv_v_f_f32m4(s1, vl);
            vfloat32m4_t vs2 = __riscv_vfmv_v_f_f32m4(s2, vl);

            vfloat32m4_t vsum = __riscv_vfadd_vv_f32m4(vs1, vs2, vl);
            vsum = __riscv_vfadd_vv_f32m4(vsum, vb, vl);
            vsum = __riscv_vfadd_vv_f32m4(vsum, vc, vl);
            vsum = __riscv_vfadd_vv_f32m4(vsum, vd, vl);

            vfloat32m4_t vzero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            for (size_t s = 1; s < vl; s *= 2) {
                vfloat32m4_t vsum_slid = __riscv_vslideup_vx_f32m4(vzero, vsum, s, vl);
                vsum = __riscv_vfadd_vv_f32m4(vsum, vsum_slid, vl);
            }
            vfloat32m4_t va = __riscv_vfadd_vf_f32m4(vsum, carry, vl);

            __riscv_vse32_v_f32m4(&a[i], va, vl);
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    struct{real_t a;real_t b;} * x = func_args->arg_info;
    real_t s1 = x->a;
    real_t s2 = x->b;

    for (int nl = 0; nl < BENCH_ITERS(1,5); nl++) {
        for (int i = 1; i < LEN_1D; ++i) {
            a[i] = a[i - 1] + s1 + s2 + b[i] + c[i] + d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s242");
}

// %2.4

real_t s243_ref(struct args_t * func_args)
{

//    node splitting
//    false dependence cycle breaking

    initialise_arrays("s243");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);
            vfloat32m4_t va_next = __riscv_vle32_v_f32m4(&a[i + 1], vl);

            vfloat32m4_t va = __riscv_vfmacc_vv_f32m4(vb, vc, vd, vl);
            vfloat32m4_t vb_new = __riscv_vfmacc_vv_f32m4(va, vd, ve, vl);
            va = __riscv_vfmacc_vv_f32m4(vb_new, va_next, vd, vl);
            __riscv_vse32_v_f32m4(&a[i], va, vl);
            __riscv_vse32_v_f32m4(&b[i], vb_new, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: node-split */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            real_t t = a[i+1];
            a[i] = b[i] + c[i  ] * d[i];
            b[i] = a[i] + d[i  ] * e[i];
            a[i] = b[i] + t     * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* stage 0: as-written */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            a[i] = b[i] + c[i  ] * d[i];
            b[i] = a[i] + d[i  ] * e[i];
            a[i] = b[i] + a[i+1] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s243");
}

// %2.4

real_t s244_ref(struct args_t * func_args)
{

//    node splitting
//    false dependence cycle breaking
// [TSVC RVV] alternative enabling path (sound loop, not a defect):
//   staged path is node-split (preload a[i+1]) + reorder (write a[i] last). BUT S3's a[i+1]
//   write is dead (S1 overwrites it next iteration) except the last element, so
//   dead-store-elimination + peel-last is an equivalent path to the same vectorizable form.

    initialise_arrays("s244");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t va_next = __riscv_vle32_v_f32m4(&a[i + 1], vl);
            vfloat32m4_t va = __riscv_vfmacc_vv_f32m4(vb, vc, vd, vl);
            vfloat32m4_t vb_new = __riscv_vfadd_vv_f32m4(vc, vb, vl);
            vfloat32m4_t va_out = __riscv_vfmacc_vv_f32m4(vb_new, va_next, vd, vl);
            __riscv_vse32_v_f32m4(&a[i + 1], va_out, vl);
            __riscv_vse32_v_f32m4(&b[i], vb_new, vl);
            __riscv_vse32_v_f32m4(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: reorder */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; ++i) {
            real_t a_next = a[i+1];
            real_t a_i    = b[i] + c[i] * d[i];
            b[i] = c[i] + b[i];
            a[i+1] = b[i] + a_next * d[i];
            a[i] = a_i;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: node-split */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; ++i) {
            real_t a_next = a[i+1];
            a[i] = b[i] + c[i] * d[i];
            b[i] = c[i] + b[i];
            a[i+1] = b[i] + a_next * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* stage 0: as-written */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; ++i) {
            a[i] = b[i] + c[i] * d[i];
            b[i] = c[i] + b[i];
            a[i+1] = b[i] + a[i+1] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s244");
}

real_t s1244_ref(struct args_t * func_args)
{

//    node splitting
//    cycle with ture and anti dependency

    initialise_arrays("s1244");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t va_next = __riscv_vle32_v_f32m8(&a[i + 1], vl);

            vfloat32m8_t va = __riscv_vfmacc_vv_f32m8(vb, vc, vc, vl);
            va = __riscv_vfmacc_vv_f32m8(va, vb, vb, vl);
            va = __riscv_vfadd_vv_f32m8(va, vc, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
            vfloat32m8_t vd = __riscv_vfadd_vv_f32m8(va, va_next, vl);
            __riscv_vse32_v_f32m8(&d[i], vd, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: node-split */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            real_t anext = a[i+1];
            a[i] = b[i] + c[i] * c[i] + b[i]*b[i] + c[i];
            d[i] = a[i] + anext;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            a[i] = b[i] + c[i] * c[i] + b[i]*b[i] + c[i];
            d[i] = a[i] + a[i+1];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1244");
}

real_t s2244_ref(struct args_t * func_args)
{

//    node splitting
//    cycle with ture and anti dependency
// [TSVC RVV] label mismatch (wrong):
//   comment says a true+anti cycle, but a is only written (never read here),
//   so it is a plain write-after-write, not a cycle.

    initialise_arrays("s2244");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[i], vl);
            vfloat32m8_t va_next = __riscv_vfadd_vv_f32m8(vb, ve, vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vc, vl);
            __riscv_vse32_v_f32m8(&a[i + 1], va_next, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            a[i+1] = b[i] + e[i];
            a[i] = b[i] + c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s2244");
}

// %2.5

real_t s251_ref(struct args_t * func_args)
{

//    scalar and array expansion
//    scalar expansion

    initialise_arrays("s251");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t vs = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);
            vs = __riscv_vfmul_vv_f32m8(vs, vs, vl);
            __riscv_vse32_v_f32m8(&a[i], vs, vl);
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    real_t s;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            s = b[i] + c[i] * d[i];
            a[i] = s * s;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s251");
}

real_t s1251_ref(struct args_t * func_args)
{

//    scalar and array expansion
//    scalar expansion

    initialise_arrays("s1251");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);

            vfloat32m4_t vs = __riscv_vfadd_vv_f32m4(vb, vc, vl);
            vfloat32m4_t vb_new = __riscv_vfadd_vv_f32m4(va, vd, vl);
            vfloat32m4_t va_new = __riscv_vfmul_vv_f32m4(vs, ve, vl);

            __riscv_vse32_v_f32m4(&a[i], va_new, vl);
            __riscv_vse32_v_f32m4(&b[i], vb_new, vl);
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    real_t s;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            s = b[i]+c[i];
            b[i] = a[i]+d[i];
            a[i] = s*e[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1251");
}

real_t s2251_ref(struct args_t * func_args)
{

//    scalar and array expansion
//    scalar expansion
// [TSVC RVV] differs from TSVC_2:
//   TSVC_2 does not initialize this loop's array (so it reads unspecified values);
//   this repo adds the initialization. the loop body is unchanged.

    initialise_arrays("s2251");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        real_t carry = (real_t)0.0;
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t vs_new = __riscv_vfadd_vv_f32m8(vb, vc, vl);
            vfloat32m8_t vs = __riscv_vfslide1up_vf_f32m8(vs_new, carry, vl);
            vfloat32m8_t va = __riscv_vfmul_vv_f32m8(vs, ve, vl);
            vfloat32m8_t vb_new = __riscv_vfadd_vv_f32m8(va, vd, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
            __riscv_vse32_v_f32m8(&b[i], vb_new, vl);
            carry = __riscv_vfmv_f_s_f32m8_f32(__riscv_vslidedown_vx_f32m8(vs_new, vl - 1, vl));
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: scalar-expansion */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        real_t s = (real_t)0.0;
        for (int i = 0; i < LEN_1D; i++) {
            real_t sc = b[i] + c[i];
            a[i] = s * e[i];
            b[i] = a[i] + d[i];
            s = sc;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        real_t s = (real_t)0.0;
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = s*e[i];
            s = b[i]+c[i];
            b[i] = a[i]+d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s2251");
}

real_t s3251_ref(struct args_t * func_args)
{

//    scalar and array expansion
//    scalar expansion
// [TSVC RVV] label mismatch (absent):
//   comment says scalar expansion, but there is no scalar; under statement-wise
//   vector execution the loop is legal as-written (no transform of any class needed).
//   added in the C port; not in the Fortran.

    initialise_arrays("s3251");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[i], vl);
            vfloat32m8_t va_next = __riscv_vfadd_vv_f32m8(vb, vc, vl);
            __riscv_vse32_v_f32m8(&a[i + 1], va_next, vl);
            vfloat32m8_t vb_new = __riscv_vfmul_vv_f32m8(vc, ve, vl);
            __riscv_vse32_v_f32m8(&b[i], vb_new, vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vd = __riscv_vfmul_vv_f32m8(va, ve, vl);
            __riscv_vse32_v_f32m8(&d[i], vd, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++){
            a[i+1] = b[i]+c[i];
            b[i]   = c[i]*e[i];
            d[i]   = a[i]*e[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s3251");
}

// %2.5

real_t s252_ref(struct args_t * func_args)
{

//    scalar and array expansion
//    loop with ambiguous scalar temporary

    initialise_arrays("s252");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        a[0] = b[0] * c[0];
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vb_prev = __riscv_vle32_v_f32m8(&b[i - 1], vl);
            vfloat32m8_t vc_prev = __riscv_vle32_v_f32m8(&c[i - 1], vl);
            vfloat32m8_t vs = __riscv_vfmul_vv_f32m8(vb, vc, vl);
            vfloat32m8_t vt = __riscv_vfmul_vv_f32m8(vb_prev, vc_prev, vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vs, vt, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    real_t t, s;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        t = (real_t) 0.;
        for (int i = 0; i < LEN_1D; i++) {
            s = b[i] * c[i];
            a[i] = s + t;
            t = s;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s252");
}

// %2.5

real_t s253_ref(struct args_t * func_args)
{

//    scalar and array expansion
//    scalar expansio assigned under if

    initialise_arrays("s253");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vbool8_t mask = __riscv_vmfgt_vv_f32m4_b8(va, vb, vl);
            vfloat32m4_t vs = __riscv_vfnmsac_vv_f32m4(va, vb, vd, vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vc = __riscv_vfadd_vv_f32m4(vc, vs, vl);
            __riscv_vse32_v_f32m4_m(mask, &c[i], vc, vl);
            __riscv_vse32_v_f32m4_m(mask, &a[i], vs, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    real_t s;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] > b[i]) {
                s = a[i] - b[i] * d[i];
                c[i] += s;
                a[i] = s;
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s253");
}

// %2.5

real_t s254_ref(struct args_t * func_args)
{

//    scalar and array expansion
//    carry around variable

    initialise_arrays("s254");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        a[0] = (b[0] + b[LEN_1D-1]) * (real_t).5;
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vb_prev = __riscv_vle32_v_f32m8(&b[i - 1], vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vb_prev, vl);
            va = __riscv_vfmul_vf_f32m8(va, (real_t).5, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    real_t x;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        x = b[LEN_1D-1];
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = (b[i] + x) * (real_t).5;
            x = b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s254");
}

// %2.5

real_t s255_ref(struct args_t * func_args)
{

//    scalar and array expansion
//    carry around variables, 2 levels

    initialise_arrays("s255");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        a[0] = (b[0] + b[LEN_1D-1] + b[LEN_1D-2]) * (real_t).333;
        a[1] = (b[1] + b[0] + b[LEN_1D-1]) * (real_t).333;
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 2; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vb_prev1 = __riscv_vle32_v_f32m8(&b[i - 1], vl);
            vfloat32m8_t vb_prev2 = __riscv_vle32_v_f32m8(&b[i - 2], vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vb_prev1, vl);
            va = __riscv_vfadd_vv_f32m8(va, vb_prev2, vl);
            va = __riscv_vfmul_vf_f32m8(va, (real_t).333, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: peel */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        a[0] = (b[0] + b[LEN_1D-1] + b[LEN_1D-2]) * (real_t).333;
        a[1] = (b[1] + b[0] + b[LEN_1D-1]) * (real_t).333;
        for (int i = 2; i < LEN_1D; i++) {
            a[i] = (b[i] + b[i-1] + b[i-2]) * (real_t).333;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    real_t x, y;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        x = b[LEN_1D-1];
        y = b[LEN_1D-2];
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = (b[i] + x + y) * (real_t).333;
            y = x;
            x = b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s255");
}

// %2.5

real_t s256_ref(struct args_t * func_args)
{

//    scalar and array expansion
//    array expansion
// [TSVC RVV] stage = loop interchange (distance-1, legality; base scalar 720K -> 62K). Legal
//   because a[] is i-invariant (recurrence reads only a[0], never written), so the cross-i WAR
//   anti-dep on a[] is benign -- array-expanding a[] per-i (the "array expansion" named above)
//   would remove it, but i-invariance means no source expansion is needed, just interchange.
//   Matches the intrinsic (computes a[] once, then vectorizes aa over i -- same i-invariance).

    initialise_arrays("s256");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            a[j] = (real_t)1.0 - a[j - 1];
        }
        for (int j = 1; j < LEN_2D; j++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t i = 0; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m8(n - i);
                vfloat32m8_t vaj = __riscv_vfmv_v_f_f32m8(a[j], vl);
                vfloat32m8_t vbb = __riscv_vle32_v_f32m8(&bb[j][i], vl);
                vfloat32m8_t vdj = __riscv_vfmv_v_f_f32m8(d[j], vl);
                vfloat32m8_t vaa = __riscv_vfmacc_vv_f32m8(vaj, vbb, vdj, vl);
                __riscv_vse32_v_f32m8(&aa[j][i], vaa, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: interchange */
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            a[j] = (real_t)1.0 - a[j - 1];
            for (int i = 0; i < LEN_2D; i++) {
                aa[j][i] = a[j] + bb[j][i]*d[j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 1; j < LEN_2D; j++) {
                a[j] = (real_t)1.0 - a[j - 1];
                aa[j][i] = a[j] + bb[j][i]*d[j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s256");
}

// %2.5

real_t s257_ref(struct args_t * func_args)
{

//    scalar and array expansion
//    array expansion

    initialise_arrays("s257");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    const ptrdiff_t stride = (ptrdiff_t)(LEN_2D * sizeof(real_t));
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            real_t ai_new = aa[LEN_2D-1][i] - a[i-1];
            size_t n = LEN_2D;
            size_t vl;
            for (size_t j = 0; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t va_prev = __riscv_vfmv_v_f_f32m8(a[i-1], vl);
                vfloat32m8_t vbb = __riscv_vlse32_v_f32m8(&bb[j][i], stride, vl);
                vfloat32m8_t vaa = __riscv_vlse32_v_f32m8(&aa[j][i], stride, vl);
                vaa = __riscv_vfsub_vv_f32m8(vaa, va_prev, vl);
                vaa = __riscv_vfadd_vv_f32m8(vaa, vbb, vl);
                __riscv_vsse32_v_f32m8(&aa[j][i], stride, vaa, vl);
            }
            a[i] = ai_new;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                a[i] = aa[j][i] - a[i-1];
                aa[j][i] = a[i] + bb[j][i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s257");
}

real_t s258_ref(struct args_t * func_args)
{

//    scalar and array expansion
//    wrap-around scalar under an if

    initialise_arrays("s258");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        real_t carry = (real_t)0.;
        size_t n = LEN_2D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);

            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vaa0 = __riscv_vle32_v_f32m4(&aa[0][i], vl);

            vbool8_t mask = __riscv_vmfgt_vf_f32m4_b8(va, 0.0f, vl);

            vfloat32m4_t vdd = __riscv_vfmul_vv_f32m4(vd, vd, vl);
            vfloat32m4_t vdd_packed = __riscv_vcompress_vm_f32m4(vdd, mask, vl);

            vuint32m4_t vrank = __riscv_viota_m_u32m4(mask, vl);
            vuint32m4_t vrank_prev = __riscv_vsub_vx_u32m4(vrank, 1, vl);
            vuint32m4_t vidx = __riscv_vmerge_vvm_u32m4(vrank_prev, vrank, mask, vl);

            vfloat32m4_t vs = __riscv_vrgather_vv_f32m4(vdd_packed, vidx, vl);

            vbool8_t m_first = __riscv_vmseq_vx_u32m4_b8(vrank, 0, vl);
            vbool8_t m_inactive = __riscv_vmnand_mm_b8(mask, mask, vl);
            vbool8_t m_carry = __riscv_vmand_mm_b8(m_inactive, m_first, vl);
            vs = __riscv_vfmerge_vfm_f32m4(vs, carry, m_carry, vl);

            vfloat32m4_t vlast = __riscv_vslidedown_vx_f32m4(vs, vl - 1, vl);
            carry = __riscv_vfmv_f_s_f32m4_f32(vlast);

            vfloat32m4_t vb = __riscv_vfmul_vv_f32m4(vs, vc, vl);
            vb = __riscv_vfadd_vv_f32m4(vb, vd, vl);
            __riscv_vse32_v_f32m4(&b[i], vb, vl);

            vfloat32m4_t vs_plus1 = __riscv_vfadd_vf_f32m4(vs, 1.0f, vl);
            vfloat32m4_t ve = __riscv_vfmul_vv_f32m4(vs_plus1, vaa0, vl);
            __riscv_vse32_v_f32m4(&e[i], ve, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    real_t s;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        s = 0.;
        for (int i = 0; i < LEN_2D; ++i) {
            if (a[i] > 0.) {
                s = d[i] * d[i];
            }
            b[i] = s * c[i] + d[i];
            e[i] = (s + (real_t)1.) * aa[0][i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s258");
}

// %2.7

real_t s261_ref(struct args_t * func_args)
{

//    scalar and array expansion
//    wrap-around scalar under an if
// [TSVC RVV] label mismatch (wrong):
//   comment names array/scalar expansion + wrap-around-under-if; the loop is scalar renaming
//   (1988 Fortran s261, reused scalar t) -- none of those constructs are present here.

    initialise_arrays("s261");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t vc_new = __riscv_vfmul_vv_f32m8(vc, vd, vl);
            __riscv_vse32_v_f32m8(&c[i], vc_new, vl);

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc_prev = __riscv_vle32_v_f32m8(&c[i - 1], vl);
            vfloat32m8_t vsum = __riscv_vfadd_vv_f32m8(va, vb, vl);
            va = __riscv_vfadd_vv_f32m8(vsum, vc_prev, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: reorder */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D; ++i) {
            real_t t2 = c[i] * d[i];
            c[i] = t2;
            real_t t1 = a[i] + b[i];
            a[i] = t1 + c[i-1];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: scalar-renaming */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D; ++i) {
            real_t t1 = a[i] + b[i];
            a[i] = t1 + c[i-1];
            real_t t2 = c[i] * d[i];
            c[i] = t2;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* stage 0: as-written (reused scalar t) */
    real_t t;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D; ++i) {
            t = a[i] + b[i];
            a[i] = t + c[i-1];
            t = c[i] * d[i];
            c[i] = t;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s261");
}

real_t s271_ref(struct args_t * func_args)
{

//    control flow
//    loop with singularity handling

    initialise_arrays("s271");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vbool4_t mask = __riscv_vmfgt_vf_f32m8_b4(vb, 0.0f, vl);
            vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
            __riscv_vse32_v_f32m8_m(mask, &a[i], vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (b[i] > (real_t)0.) {
                a[i] += b[i] * c[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s271");
}

// %2.7

real_t s272_ref(struct args_t * func_args)
{

//    control flow
//    loop with independent conditional

    initialise_arrays("s272");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int t = *(int*)func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);
            vbool8_t mask = __riscv_vmfge_vf_f32m4_b8(ve, (real_t)t, vl);
            vfloat32m4_t va_new = __riscv_vfmacc_vv_f32m4(va, vc, vd, vl);
            __riscv_vse32_v_f32m4_m(mask, &a[i], va_new, vl);
            vfloat32m4_t vb_new = __riscv_vfmacc_vv_f32m4(vb, vc, vc, vl);
            __riscv_vse32_v_f32m4_m(mask, &b[i], vb_new, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int t = *(int*)func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (e[i] >= t) {
                a[i] += c[i] * d[i];
                b[i] += c[i] * c[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s272");
}

// %2.7

real_t s273_ref(struct args_t * func_args)
{

//    control flow
//    simple loop with dependent conditional

    initialise_arrays("s273");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);
            va = __riscv_vfmacc_vv_f32m4(va, vd, ve, vl);
            __riscv_vse32_v_f32m4(&a[i], va, vl);
            vbool8_t mask = __riscv_vmflt_vf_f32m4_b8(va, 0.0f, vl);
            vfloat32m4_t vb_new = __riscv_vfmacc_vv_f32m4(vb, vd, ve, vl);
            __riscv_vse32_v_f32m4_m(mask, &b[i], vb_new, vl);
            vfloat32m4_t vc_new = __riscv_vfmacc_vv_f32m4(vc, va, vd, vl);
            __riscv_vse32_v_f32m4(&c[i], vc_new, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += d[i] * e[i];
            if (a[i] < (real_t)0.)
                b[i] += d[i] * e[i];
            c[i] += a[i] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s273");
}

// %2.7

real_t s274_ref(struct args_t * func_args)
{

//    control flow
//    complex loop with dependent conditional

    initialise_arrays("s274");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);
            vfloat32m4_t va = __riscv_vfmacc_vv_f32m4(vc, ve, vd, vl);
            __riscv_vse32_v_f32m4(&a[i], va, vl);
            vbool8_t m_pos = __riscv_vmfgt_vf_f32m4_b8(va, 0.0f, vl);
            vfloat32m4_t vb_new = __riscv_vfadd_vv_f32m4(va, vb, vl);
            __riscv_vse32_v_f32m4_m(m_pos, &b[i], vb_new, vl);
            vbool8_t m_nonpos = __riscv_vmnot_m_b8(m_pos, vl);
            vfloat32m4_t va_else = __riscv_vfmul_vv_f32m4(vd, ve, vl);
            __riscv_vse32_v_f32m4_m(m_nonpos, &a[i], va_else, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = c[i] + e[i] * d[i];
            if (a[i] > (real_t)0.) {
                b[i] = a[i] + b[i];
            } else {
                a[i] = d[i] * e[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s274");
}

// %2.7

real_t s275_ref(struct args_t * func_args)
{

//    control flow
//    if around inner loop, interchanging needed

    initialise_arrays("s275");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < 10*BENCH_ITERS(1, LEN_2D); nl++) {
        size_t n = LEN_2D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vaa0 = __riscv_vle32_v_f32m8(&aa[0][i], vl);
            vbool4_t mask = __riscv_vmfgt_vf_f32m8_b4(vaa0, 0.0f, vl);
            for (int j = 1; j < LEN_2D; j++) {
                vfloat32m8_t vaa_prev = __riscv_vle32_v_f32m8_m(mask, &aa[j-1][i], vl);
                vfloat32m8_t vbb = __riscv_vle32_v_f32m8_m(mask, &bb[j][i], vl);
                vfloat32m8_t vcc = __riscv_vle32_v_f32m8_m(mask, &cc[j][i], vl);
                vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8_m(mask, vaa_prev, vbb, vcc, vl);
                __riscv_vse32_v_f32m8_m(mask, &aa[j][i], vres, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: interchange */
    for (int nl = 0; nl < 10*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            for (int i = 0; i < LEN_2D; i++) {
                if (aa[0][i] > (real_t)0.)
                    aa[j][i] = aa[j-1][i] + bb[j][i] * cc[j][i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < 10*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            if (aa[0][i] > (real_t)0.) {
                for (int j = 1; j < LEN_2D; j++) {
                    aa[j][i] = aa[j-1][i] + bb[j][i] * cc[j][i];
                }
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s275");
}

real_t s2275_ref(struct args_t * func_args)
{

//    loop distribution is needed to be able to interchange
// [TSVC RVV] profitability -- interchange for locality:
//   aa[j][i] is column-strided in inner-j; distribution (peel a[i]) then interchange
//   makes it unit-stride (i inner). legal as-written; the transform is for locality.

    initialise_arrays("s2275");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        real_t *aa_flat = &aa[0][0];
        const real_t *bb_flat = &bb[0][0];
        const real_t *cc_flat = &cc[0][0];
        size_t n2 = LEN_2D * LEN_2D;
        size_t vl;
        for (size_t i = 0; i < n2; i += vl) {
            vl = __riscv_vsetvl_e32m8(n2 - i);
            vfloat32m8_t vaa = __riscv_vle32_v_f32m8(&aa_flat[i], vl);
            vfloat32m8_t vbb = __riscv_vle32_v_f32m8(&bb_flat[i], vl);
            vfloat32m8_t vcc = __riscv_vle32_v_f32m8(&cc_flat[i], vl);
            vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(vaa, vbb, vcc, vl);
            __riscv_vse32_v_f32m8(&aa_flat[i], vres, vl);
        }
        size_t n1 = LEN_2D;
        for (size_t i = 0; i < n1; i += vl) {
            vl = __riscv_vsetvl_e32m8(n1 - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t va = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: interchange */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 0; j < LEN_2D; j++)
            for (int i = 0; i < LEN_2D; i++)
                aa[j][i] = aa[j][i] + bb[j][i] * cc[j][i];
        for (int i = 0; i < LEN_2D; i++)
            a[i] = b[i] + c[i] * d[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: distribute */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++)
            for (int j = 0; j < LEN_2D; j++)
                aa[j][i] = aa[j][i] + bb[j][i] * cc[j][i];
        for (int i = 0; i < LEN_2D; i++)
            a[i] = b[i] + c[i] * d[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* stage 0: as-written */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                aa[j][i] = aa[j][i] + bb[j][i] * cc[j][i];
            }
            a[i] = b[i] + c[i] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s2275");
}

// %2.7

real_t s276_ref(struct args_t * func_args)
{

//    control flow
//    if test using loop index

    initialise_arrays("s276");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int mid = (LEN_1D/2);
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t mid_lo = (size_t)(mid - 1);
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < mid_lo; i += vl) {
            vl = __riscv_vsetvl_e32m8(mid_lo - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
            __riscv_vse32_v_f32m8(&a[i], vres, vl);
        }
        for (size_t i = mid_lo; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(va, vb, vd, vl);
            __riscv_vse32_v_f32m8(&a[i], vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int mid = (LEN_1D/2);
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (i+1 < mid) {
                a[i] += b[i] * c[i];
            } else {
                a[i] += b[i] * d[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s276");
}

// %2.7
real_t s277_ref(struct args_t * func_args)
{

//    control flow
//    test for dependences arising from guard variable computation.
// [TSVC RVV] distribute: S2 (b[i+1], gated by a[i]<0) must fully complete before S1's guard
//   reads the updated b[i] -- hence two full passes, not one fused masked loop.

    initialise_arrays("s277");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        {
            size_t n = LEN_1D - 1;
            size_t vl;
            for (size_t i = 0; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m4(n - i);
                vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
                vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
                vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
                vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);
                vbool8_t m_aneg = __riscv_vmflt_vf_f32m4_b8(va, 0.0f, vl);
                vfloat32m4_t vb_next = __riscv_vfmacc_vv_f32m4(vc, vd, ve, vl);
                __riscv_vse32_v_f32m4_m(m_aneg, &b[i + 1], vb_next, vl);
            }
        }
        {
            size_t n = LEN_1D - 1;
            size_t vl;
            for (size_t i = 0; i < n; i += vl) {
                vl = __riscv_vsetvl_e32m4(n - i);
                vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
                vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
                vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
                vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
                vbool8_t m_aneg = __riscv_vmflt_vf_f32m4_b8(va, 0.0f, vl);
                vbool8_t m_bneg = __riscv_vmflt_vf_f32m4_b8(vb, 0.0f, vl);
                vbool8_t mask = __riscv_vmand_mm_b8(m_aneg, m_bneg, vl);
                vfloat32m4_t va_new = __riscv_vfmacc_vv_f32m4(va, vc, vd, vl);
                __riscv_vse32_v_f32m4_m(mask, &a[i], va_new, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: distribute */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) if (a[i] < (real_t)0.) b[i+1] = c[i] + d[i] * e[i];
        for (int i = 0; i < LEN_1D-1; i++) if (a[i] < (real_t)0. && b[i] < (real_t)0.) a[i] += c[i] * d[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: goto-normalization */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            if (a[i] < (real_t)0.) {
                if (b[i] < (real_t)0.) a[i] += c[i] * d[i];
                b[i+1] = c[i] + d[i] * e[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* stage 0: goto */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
                if (a[i] >= (real_t)0.) {
                    goto L20;
                }
                if (b[i] >= (real_t)0.) {
                    goto L30;
                }
                a[i] += c[i] * d[i];
L30:
                b[i+1] = c[i] + d[i] * e[i];
L20:
;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s277");
}

// %2.7

real_t s278_ref(struct args_t * func_args)
{

//    control flow
//    if/goto to block if-then-else

    initialise_arrays("s278");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);
            vbool8_t m_pos = __riscv_vmfgt_vf_f32m4_b8(va, 0.0f, vl);
            vbool8_t m_nonpos = __riscv_vmnot_m_b8(m_pos, vl);
            vfloat32m4_t vc_new = __riscv_vfmacc_vv_f32m4(__riscv_vfneg_v_f32m4(vc, vl), vd, ve, vl);
            __riscv_vse32_v_f32m4_m(m_pos, &c[i], vc_new, vl);
            vfloat32m4_t vb_new = __riscv_vfmacc_vv_f32m4(__riscv_vfneg_v_f32m4(vb, vl), vd, ve, vl);
            __riscv_vse32_v_f32m4_m(m_nonpos, &b[i], vb_new, vl);
            vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t va_new = __riscv_vfmacc_vv_f32m4(vb, vc, vd, vl);
            __riscv_vse32_v_f32m4(&a[i], va_new, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] > (real_t)0.) {
                goto L20;
            }
            b[i] = -b[i] + d[i] * e[i];
            goto L30;
L20:
            c[i] = -c[i] + d[i] * e[i];
L30:
            a[i] = b[i] + c[i] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s278");
}

// %2.7

real_t s279_ref(struct args_t * func_args)
{

//    control flow
//    vector if/gotos

    initialise_arrays("s279");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);
            vbool8_t m_pos = __riscv_vmfgt_vf_f32m4_b8(va, 0.0f, vl);
            vfloat32m4_t vc_new = __riscv_vfmacc_vv_f32m4(__riscv_vfneg_v_f32m4(vc, vl), ve, ve, vl);
            __riscv_vse32_v_f32m4_m(m_pos, &c[i], vc_new, vl);
            vbool8_t m_else = __riscv_vmnot_m_b8(m_pos, vl);
            vfloat32m4_t vb_new = __riscv_vfmacc_vv_f32m4(__riscv_vfneg_v_f32m4(vb, vl), vd, vd, vl);
            __riscv_vse32_v_f32m4_m(m_else, &b[i], vb_new, vl);
            vbool8_t m_bgt = __riscv_vmfgt_vv_f32m4_b8(vb_new, va, vl);
            vbool8_t m_cadd = __riscv_vmand_mm_b8(m_else, m_bgt, vl);
            vfloat32m4_t vc_add = __riscv_vfmacc_vv_f32m4(vc, vd, ve, vl);
            __riscv_vse32_v_f32m4_m(m_cadd, &c[i], vc_add, vl);
            vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t va_new = __riscv_vfmacc_vv_f32m4(vb, vc, vd, vl);
            __riscv_vse32_v_f32m4(&a[i], va_new, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] > (real_t)0.) {
                goto L20;
            }
            b[i] = -b[i] + d[i] * d[i];
            if (b[i] <= a[i]) {
                goto L30;
            }
            c[i] += d[i] * e[i];
            goto L30;
L20:
            c[i] = -c[i] + e[i] * e[i];
L30:
            a[i] = b[i] + c[i] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s279");
}

real_t s1279_ref(struct args_t * func_args)
{

//    control flow
//    vector if/gotos

    initialise_arrays("s1279");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);
            vbool8_t m_aneg = __riscv_vmflt_vf_f32m4_b8(va, 0.0f, vl);
            vbool8_t m_bgt = __riscv_vmfgt_vv_f32m4_b8(vb, va, vl);
            vbool8_t mask = __riscv_vmand_mm_b8(m_aneg, m_bgt, vl);
            vfloat32m4_t vc_new = __riscv_vfmacc_vv_f32m4(vc, vd, ve, vl);
            __riscv_vse32_v_f32m4_m(mask, &c[i], vc_new, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] < (real_t)0.) {
                if (b[i] > a[i]) {
                    c[i] += d[i] * e[i];
                }
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1279");
}

// %2.7

//int s2710( real_t x)
real_t s2710_ref(struct args_t * func_args)
{

//    control flow
//    scalar and vector ifs

    initialise_arrays("s2710");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int x = *(int*)func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);
            vbool8_t m_agtb = __riscv_vmfgt_vv_f32m4_b8(va, vb, vl);
            vfloat32m4_t va_new = __riscv_vfmacc_vv_f32m4(va, vb, vd, vl);
            __riscv_vse32_v_f32m4_m(m_agtb, &a[i], va_new, vl);
            if (LEN_1D > 10) {
                vfloat32m4_t vc_then = __riscv_vfmacc_vv_f32m4(vc, vd, vd, vl);
                __riscv_vse32_v_f32m4_m(m_agtb, &c[i], vc_then, vl);
            } else {
                vfloat32m4_t vc_then = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(vd, ve, vl), 1., vl);
                __riscv_vse32_v_f32m4_m(m_agtb, &c[i], vc_then, vl);
            }
            vbool8_t m_else = __riscv_vmnot_m_b8(m_agtb, vl);
            vfloat32m4_t vb_new = __riscv_vfmacc_vv_f32m4(va, ve, ve, vl);
            __riscv_vse32_v_f32m4_m(m_else, &b[i], vb_new, vl);
            if (x > 0) {
                vfloat32m4_t vc_else = __riscv_vfmacc_vv_f32m4(va, vd, vd, vl);
                __riscv_vse32_v_f32m4_m(m_else, &c[i], vc_else, vl);
            } else {
                vfloat32m4_t vc_else = __riscv_vfmacc_vv_f32m4(vc, ve, ve, vl);
                __riscv_vse32_v_f32m4_m(m_else, &c[i], vc_else, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int x = *(int*)func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] > b[i]) {
                a[i] += b[i] * d[i];
                if (LEN_1D > 10) {
                    c[i] += d[i] * d[i];
                } else {
                    c[i] = d[i] * e[i] + (real_t)1.;
                }
            } else {
                b[i] = a[i] + e[i] * e[i];
                if (x > (real_t)0.) {
                    c[i] = a[i] + d[i] * d[i];
                } else {
                    c[i] += e[i] * e[i];
                }
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s2710");
}

// %2.7

real_t s2711_ref(struct args_t * func_args)
{

//    control flow
//    semantic if removal

    initialise_arrays("s2711");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vbool4_t mask = __riscv_vmfne_vf_f32m8_b4(vb, 0., vl);
            vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
            __riscv_vse32_v_f32m8_m(mask, &a[i], vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (b[i] != (real_t)0.0) {
                a[i] += b[i] * c[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s2711");
}

// %2.7

real_t s2712_ref(struct args_t * func_args)
{

//    control flow
//    if to elemental min

    initialise_arrays("s2712");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vbool4_t mask = __riscv_vmfgt_vv_f32m8_b4(va, vb, vl);
            vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
            __riscv_vse32_v_f32m8_m(mask, &a[i], vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] > b[i]) {
                a[i] += b[i] * c[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s2712");
}

real_t s281_ref(struct args_t * func_args)
{

//    crossing thresholds
//    index set splitting

    initialise_arrays("s281");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    const ptrdiff_t stride_rev = -(ptrdiff_t)sizeof(real_t);
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t mid = LEN_1D / 2;
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < mid; i += vl) {
            vl = __riscv_vsetvl_e32m8(mid - i);
            vfloat32m8_t va_rev = __riscv_vlse32_v_f32m8(&a[LEN_1D - 1 - i], stride_rev, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vx = __riscv_vfmacc_vv_f32m8(va_rev, vb, vc, vl);
            __riscv_vse32_v_f32m8(&b[i], vx, vl);
            vfloat32m8_t va = __riscv_vfsub_vf_f32m8(vx, 1, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        for (size_t i = mid; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va_rev = __riscv_vlse32_v_f32m8(&a[LEN_1D - 1 - i], stride_rev, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vx = __riscv_vfmacc_vv_f32m8(va_rev, vb, vc, vl);
            __riscv_vse32_v_f32m8(&b[i], vx, vl);
            vfloat32m8_t va = __riscv_vfsub_vf_f32m8(vx, 1, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: index-set-split */
    real_t x;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D/2; i++) {
            real_t xx = a[LEN_1D-i-1] + b[i] * c[i];
            a[i] = xx-(real_t)1.0; b[i] = xx;
        }
        for (int i = LEN_1D/2; i < LEN_1D; i++) {
            real_t xx = a[LEN_1D-i-1] + b[i] * c[i];
            a[i] = xx-(real_t)1.0; b[i] = xx;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    real_t x;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            x = a[LEN_1D-i-1] + b[i] * c[i];
            a[i] = x-(real_t)1.0;
            b[i] = x;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s281");
}

real_t s1281_ref(struct args_t * func_args)
{

//    crossing thresholds
//    index set splitting
// [TSVC RVV] label mismatch (absent):
//   comment is copied from s281 ("reverse access"), but this reads a[i] forward --
//   no reversal, fully parallel. added in the C port; not in the original Fortran.

    initialise_arrays("s1281");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);

            vfloat32m4_t vsum = __riscv_vfmacc_vv_f32m4(ve, va, vd, vl);
            vfloat32m4_t vx = __riscv_vfmacc_vv_f32m4(vsum, vb, vc, vl);
            vfloat32m4_t va_new = __riscv_vfsub_vf_f32m4(vx, 1.0f, vl);

            __riscv_vse32_v_f32m4(&a[i], va_new, vl);
            __riscv_vse32_v_f32m4(&b[i], vx, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    real_t x;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            x = b[i]*c[i] + a[i]*d[i] + e[i];
            a[i] = x-(real_t)1.0;
            b[i] = x;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1281");
}

// %2.9

real_t s291_ref(struct args_t * func_args)
{

//    loop peeling
//    wrap around variable, 1 level

    initialise_arrays("s291");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        a[0] = (b[0] + b[LEN_1D-1]) * 0.5f;
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vb_prev = __riscv_vle32_v_f32m8(&b[i - 1], vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vb_prev, vl);
            va = __riscv_vfmul_vf_f32m8(va, 0.5f, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: peel */
    int im1;
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        a[0] = (b[0] + b[LEN_1D-1]) * (real_t).5;
        for (int i = 1; i < LEN_1D; i++) a[i] = (b[i] + b[i-1]) * (real_t).5;
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    int im1;
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        im1 = LEN_1D-1;
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = (b[i] + b[im1]) * (real_t).5;
            im1 = i;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s291");
}

// %2.9

real_t s292_ref(struct args_t * func_args)
{

//    loop peeling
//    wrap around variable, 2 levels

    initialise_arrays("s292");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        a[0] = (b[0] + b[LEN_1D-1] + b[LEN_1D-2]) * 0.333f;
        a[1] = (b[1] + b[0] + b[LEN_1D-1]) * 0.333f;
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 2; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vb_prev1 = __riscv_vle32_v_f32m8(&b[i - 1], vl);
            vfloat32m8_t vb_prev2 = __riscv_vle32_v_f32m8(&b[i - 2], vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vb_prev1, vl);
            va = __riscv_vfadd_vv_f32m8(va, vb_prev2, vl);
            va = __riscv_vfmul_vf_f32m8(va, 0.333f, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: peel */
    int im1, im2;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        a[0] = (b[0] + b[LEN_1D-1] + b[LEN_1D-2]) * (real_t).333;
        a[1] = (b[1] + b[0]        + b[LEN_1D-1]) * (real_t).333;
        for (int i = 2; i < LEN_1D; i++)
            a[i] = (b[i] + b[i-1] + b[i-2]) * (real_t).333;
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    int im1, im2;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        im1 = LEN_1D-1;
        im2 = LEN_1D-2;
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = (b[i] + b[im1] + b[im2]) * (real_t).333;
            im2 = im1;
            im1 = i;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s292");
}

real_t s293_ref(struct args_t * func_args)
{

//    loop peeling
//    a(i)=a(0) with actual dependence cycle, loop is vectorizable

    initialise_arrays("s293");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        real_t a0 = a[0];
        for (size_t i = 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va0 = __riscv_vfmv_v_f_f32m8(a0, vl);
            __riscv_vse32_v_f32m8(&a[i], va0, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: peel */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        a[0] = a[0];
        for (int i = 1; i < LEN_1D; i++) {
            a[i] = a[0];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = a[0];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s293");
}

real_t s2101_ref(struct args_t * func_args)
{

//    diagonals
//    main diagonal calculation
// [TSVC RVV] main-diagonal access aa[i][i] has CONSTANT stride (LEN_2D+1) -- use native strided
//   vlse/vsse, NOT gather/scatter. A gather here inflates real hardware cost (element-serialized)
//   while spike instret hides it (see feedback: instret-hides-gather). Earlier vluxei was a defect.

    initialise_arrays("s2101");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    const ptrdiff_t stride = (ptrdiff_t)((LEN_2D + 1) * sizeof(real_t));
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t n = LEN_2D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vaa = __riscv_vlse32_v_f32m8(&aa[i][i], stride, vl);
            vfloat32m8_t vbb = __riscv_vlse32_v_f32m8(&bb[i][i], stride, vl);
            vfloat32m8_t vcc = __riscv_vlse32_v_f32m8(&cc[i][i], stride, vl);
            vaa = __riscv_vfmacc_vv_f32m8(vaa, vbb, vcc, vl);
            __riscv_vsse32_v_f32m8(&aa[i][i], stride, vaa, vl);
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            aa[i][i] += bb[i][i] * cc[i][i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s2101");
}

// %2.12

real_t s2102_ref(struct args_t * func_args)
{

//    diagonals
//    identity matrix, best results vectorize both inner and outer loops
// [TSVC RVV] diagonal write aa[i][i]=1 has CONSTANT stride (LEN_2D+1) -- strided vsse, not
//   scatter (see feedback: instret-hides-gather).

    initialise_arrays("s2102");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    const ptrdiff_t stride = (ptrdiff_t)((LEN_2D + 1) * sizeof(real_t));
    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t j = 0; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t vzero = __riscv_vfmv_v_f_f32m8(0., vl);
                __riscv_vse32_v_f32m8(&aa[i][j], vzero, vl);
            }
        }
        size_t n = LEN_2D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t vone = __riscv_vfmv_v_f_f32m8(1.0f, vl);
            __riscv_vsse32_v_f32m8(&aa[i][i], stride, vone, vl);
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                aa[j][i] = (real_t)0.;
            }
            aa[i][i] = (real_t)1.;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s2102");
}

// %2.11

real_t s2111_ref(struct args_t * func_args)
{

//    wavefronts, it will make jump in data access
// [TSVC RVV] anti-diagonal wavefront: element k of diagonal d sits at aa[j_lo+k][d-(j_lo+k)],
//   constant stride LEN_2D-1. Reciprocal-multiply matches clang's -ffast-math lowering of /1.9
//   (exact checksum parity with base/stage) and shaves a divide; the strided m8 strategy is kept
//   as the ceiling -- 3.5x faster than clang's auto-vec of the skew.

    initialise_arrays("s2111");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    const ptrdiff_t stride = (ptrdiff_t)((LEN_2D - 1) * sizeof(real_t));

    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {

        for (int d = 2; d <= 2*(LEN_2D-1); d++) {
            int j_lo = (d <= LEN_2D) ? 1           : (d - LEN_2D + 1);
            int j_hi = (d <= LEN_2D) ? (d - 1)     : (LEN_2D - 1);

            int diag_len = j_hi - j_lo + 1;
            if (diag_len <= 0) continue;

            size_t n = (size_t)diag_len;
            size_t vl;
            for (size_t k = 0; k < n; k += vl) {
                vl = __riscv_vsetvl_e32m8(n - k);
                int j = j_lo + (int)k;

                vfloat32m8_t vleft = __riscv_vlse32_v_f32m8(&aa[j][d - j - 1], stride, vl);
                vfloat32m8_t vup = __riscv_vlse32_v_f32m8(&aa[j - 1][d - j], stride, vl);

                vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vleft, vup, vl);
                vres = __riscv_vfmul_vf_f32m8(vres, 1.0f / 1.9f, vl);

                __riscv_vsse32_v_f32m8(&aa[j][d - j], stride, vres, vl);
            }
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: skew */
    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        for (int dg = 2; dg <= 2*(LEN_2D-1); dg++) {
            int jlo = dg-(LEN_2D-1); if (jlo < 1) jlo = 1;
            int jhi = dg-1;          if (jhi > LEN_2D-1) jhi = LEN_2D-1;
            for (int j = jlo; j <= jhi; j++)
                aa[j][dg-j] = (aa[j][dg-j-1] + aa[j-1][dg-j])/1.9f;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            for (int i = 1; i < LEN_2D; i++) {
                aa[j][i] = (aa[j][i-1] + aa[j-1][i])/1.9f;
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s2111");
}

// %3.1

real_t s311_ref(struct args_t *func_args)
{

//    reductions
//    sum reduction

    initialise_arrays("s311");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t sum;
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vsum = __riscv_vfadd_vv_f32m8_tu(vsum, vsum, va, vl);
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);
        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }
#else  /* staged scalar source */
    real_t sum;
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        sum = (real_t)0.;
        for (int i = 0; i < LEN_1D; i++) {
            sum += a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s311");
}

real_t test_ref(real_t* A){
  real_t s = (real_t)0.0;
  for (int i = 0; i < 4; i++)
    s += A[i];
  return s;
}

real_t s31111_ref(struct args_t * func_args)
{

//    reductions
//    sum reduction
// [TSVC RVV] 32 contiguous elements fit one m8 group (vlmax>=32 for VLEN>=128):
//   load once and reduce -- no accumulator, no zero-init.

    initialise_arrays("s31111");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t sum;
    for (int nl = 0; nl < BENCH_ITERS(2000, 1); nl++) {
        size_t vl = __riscv_vsetvl_e32m8(32);
        vfloat32m8_t va = __riscv_vle32_v_f32m8(a, vl);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(va, vzero, vl);
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);

        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }
#else  /* staged scalar source */
    real_t sum;
    for (int nl = 0; nl < BENCH_ITERS(2000, 1); nl++) {
        sum = (real_t)0.;
        sum += test(a);
        sum += test(&a[4]);
        sum += test(&a[8]);
        sum += test(&a[12]);
        sum += test(&a[16]);
        sum += test(&a[20]);
        sum += test(&a[24]);
        sum += test(&a[28]);
        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s31111");
}

// %3.1

real_t s312_ref(struct args_t *func_args)
{

//    reductions
//    product reduction

    initialise_arrays("s312");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t prod = 0.0f;

    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vprod = __riscv_vfmv_v_f_f32m8(1.0f, vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vprod = __riscv_vfmul_vv_f32m8_tu(vprod, vprod, va, vl);
        }

        for (size_t half = vlmax >> 1; half > 0; half >>= 1)
            vprod = __riscv_vfmul_vv_f32m8(vprod, __riscv_vslidedown_vx_f32m8(vprod, half, vlmax), half);
        prod = __riscv_vfmv_f_s_f32m8_f32(vprod);

        dummy(a, b, c, d, e, aa, bb, cc, prod);
    }

    BENCH_STOP(func_args);
    return prod;
#else  /* staged scalar source */
    real_t prod;
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        prod = (real_t)1.;
        for (int i = 0; i < LEN_1D; i++) {
            prod *= a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, prod);
    }

    BENCH_STOP(func_args);
    return prod;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s312");
}

// %3.1
real_t s313_ref(struct args_t * func_args)
{

//    reductions
//    dot product

    initialise_arrays("s313");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t dot;
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vsum = __riscv_vfmacc_vv_f32m8_tu(vsum, va, vb, vl);
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);
        dot = __riscv_vfmv_f_s_f32m1_f32(vred);

        dummy(a, b, c, d, e, aa, bb, cc, dot);
    }

    BENCH_STOP(func_args);
    return dot;
#else  /* staged scalar source */
    real_t dot;
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        dot = (real_t)0.;
        for (int i = 0; i < LEN_1D; i++) {
            dot += a[i] * b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, dot);
    }

    BENCH_STOP(func_args);
    return dot;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s313");
}

// %3.1
real_t s314_ref(struct args_t * func_args)
{

//    reductions
//    if to max reduction

    initialise_arrays("s314");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t x;
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8(a[0], vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vmax = __riscv_vfmax_vv_f32m8_tu(vmax, vmax, va, vl);
        }

        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(a[0], 1);
        vfloat32m1_t vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);
        x = __riscv_vfmv_f_s_f32m1_f32(vred);

        dummy(a, b, c, d, e, aa, bb, cc, x);
    }

    BENCH_STOP(func_args);
    return x;
#else  /* staged scalar source */
    /* max reduction: distance-0 idiom (vfredmax); no enabling transform needed */
    real_t x;
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        x = a[0];
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] > x) {
                x = a[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, x);
    }

    BENCH_STOP(func_args);
    return x;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s314");
}

// %3.1

real_t s315_ref(struct args_t * func_args)
{

// %3.1

    initialise_arrays("s315");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int i = 0; i < LEN_1D; i++)
        a[i] = (i * 7) % LEN_1D;

    real_t x, chksum;
    int64_t index;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {

        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8(a[0], vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vmax = __riscv_vfmax_vv_f32m8_tu(vmax, vmax, va, vl);
        }

        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(a[0], 1);
        vfloat32m1_t vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);
        x = __riscv_vfmv_f_s_f32m1_f32(vred);

        index = 0;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vbool4_t mask = __riscv_vmfeq_vf_f32m8_b4(va, x, vl);
            long first = __riscv_vfirst_m_b4(mask, vl);
            if (first >= 0) {
                index = (int64_t)(i + (size_t)first);
                break;
            }
        }

        chksum = x + (real_t) index;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }

    BENCH_STOP(func_args);
    return index + x + 1;
#else  /* staged scalar source */
    for (int i = 0; i < LEN_1D; i++)
        a[i] = (i * 7) % LEN_1D;

    real_t x, chksum;
    int index;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        x = a[0];
        index = 0;
        for (int i = 0; i < LEN_1D; ++i) {
            if (a[i] > x) {
                x = a[i];
                index = i;
            }
        }
        chksum = x + (real_t) index;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }

    BENCH_STOP(func_args);
    return index + x + 1;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s315");
}

real_t s316_ref(struct args_t * func_args)
{

//    reductions
//    if to min reduction

    initialise_arrays("s316");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t x;
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vmin = __riscv_vfmv_v_f_f32m8(a[0], vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vmin = __riscv_vfmin_vv_f32m8_tu(vmin, vmin, va, vl);
        }

        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(a[0], 1);
        vfloat32m1_t vred = __riscv_vfredmin_vs_f32m8_f32m1(vmin, vinit, vlmax);
        x = __riscv_vfmv_f_s_f32m1_f32(vred);

        dummy(a, b, c, d, e, aa, bb, cc, x);
    }

    BENCH_STOP(func_args);
    return x;
#else  /* staged scalar source */
    /* min reduction: distance-0 idiom (vfredmin); no enabling transform needed */
    real_t x;
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        x = a[0];
        for (int i = 1; i < LEN_1D; ++i) {
            if (a[i] < x) {
                x = a[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, x);
    }

    BENCH_STOP(func_args);
    return x;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s316");
}
// %3.1

real_t s317_ref(struct args_t * func_args)
{

//    reductions
//    product reduction
// [TSVC RVV] constant-factor product, no memory access. VLA transcription of clang's
//   auto-vec strategy: interleave-by-2 with the two constant multiplies folded into one
//   vfmul.vf by 0.99^2, so each strip covers 2*vlmax virtual factors (clang does this at
//   fixed VL 8/m2; here m8). No product-reduction instruction exists, so tree-reduce the
//   lanes in-register via vslidedown halving; remainder handled VLA with one full-factor
//   strip plus a _tu partial strip, no scalar tail.

    initialise_arrays("s317");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t q;
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vprod = __riscv_vfmv_v_f_f32m8(1.0f, vlmax);

        size_t n = LEN_1D / 2;
        while (n >= 2 * vlmax) {
            vprod = __riscv_vfmul_vf_f32m8(vprod, 0.99f * 0.99f, vlmax);
            n -= 2 * vlmax;
        }
        if (n >= vlmax) {
            vprod = __riscv_vfmul_vf_f32m8(vprod, 0.99f, vlmax);
            n -= vlmax;
        }
        vprod = __riscv_vfmul_vf_f32m8_tu(vprod, vprod, 0.99f, n);

        for (size_t half = vlmax >> 1; half > 0; half >>= 1)
            vprod = __riscv_vfmul_vv_f32m8(vprod, __riscv_vslidedown_vx_f32m8(vprod, half, vlmax), half);
        q = __riscv_vfmv_f_s_f32m8_f32(vprod);

        dummy(a, b, c, d, e, aa, bb, cc, q);
    }

    BENCH_STOP(func_args);
    return q;
#else  /* staged scalar source */
    real_t q;
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        q = (real_t)1.;
        for (int i = 0; i < LEN_1D/2; i++) {
            q *= (real_t).99;
        }
        dummy(a, b, c, d, e, aa, bb, cc, q);
    }

    BENCH_STOP(func_args);
    return q;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s317");
}

// %3.1

real_t s318_ref(struct args_t * func_args)
{

//    reductions
//    isamax, max absolute value, increments not equal to 1
// [TSVC RVV] RESIDUAL (argmax idiom): this is isamax -- max-abs WITH its index. The index reduction
//   is not auto-vectorizable; the intrinsic needs a 2-pass idiom (vfredmax for the max, then vfirst
//   for the index) that is NOT C-expressible. The stage below is only a goto->if normalization and
//   does NOT enable clang (stays scalar 104022 == base); s318 stays residual.

    initialise_arrays("s318");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int inc = *(int*)func_args->arg_info;

    int index;
    real_t max, chksum;
    const ptrdiff_t stride = (ptrdiff_t)(inc * sizeof(real_t));

    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        max = ABS(a[0]);
        vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8(max, vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vlse32_v_f32m8(&a[i * inc], stride, vl);
            vfloat32m8_t vabs_a = __riscv_vfsgnjx_vv_f32m8(va, va, vl);
            vmax = __riscv_vfmax_vv_f32m8_tu(vmax, vmax, vabs_a, vl);
        }
        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(max, 1);
        vfloat32m1_t vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);
        max = __riscv_vfmv_f_s_f32m1_f32(vred);

        index = 0;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vlse32_v_f32m8(&a[i * inc], stride, vl);
            vfloat32m8_t vabs_a = __riscv_vfsgnjx_vv_f32m8(va, va, vl);
            vbool4_t mask = __riscv_vmfeq_vf_f32m8_b4(vabs_a, max, vl);
            long first = __riscv_vfirst_m_b4(mask, vl);
            if (first >= 0) {
                index = (int)(i + (size_t)first);
                break;
            }
        }
        chksum = max + (real_t) index;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }
    BENCH_STOP(func_args);
    return max + index + 1;
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: goto-normalization */
    int inc = *(int*)func_args->arg_info;

    int k, index;
    real_t max, chksum;
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        k = 0;
        index = 0;
        max = ABS(a[0]);
        k += inc;
        for (int i = 1; i < LEN_1D; i++) {
            if (ABS(a[k]) > max) { index = i; max = ABS(a[k]); }
            k += inc;
        }
        chksum = max + (real_t) index;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }

    BENCH_STOP(func_args);
    return max + index + 1;
#else
    int inc = *(int*)func_args->arg_info;

    int k, index;
    real_t max, chksum;
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        k = 0;
        index = 0;
        max = ABS(a[0]);
        k += inc;
        for (int i = 1; i < LEN_1D; i++) {
            if (ABS(a[k]) <= max) {
                goto L5;
            }
            index = i;
            max = ABS(a[k]);
L5:
            k += inc;
        }
        chksum = max + (real_t) index;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }

    BENCH_STOP(func_args);
    return max + index + 1;
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s318");
}

// %3.1

real_t s319_ref(struct args_t * func_args)
{

//    reductions
//    coupled reductions

    initialise_arrays("s319");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t sum;
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++){
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[i], vl);

            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vc, vd, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
            vfloat32m8_t vb = __riscv_vfadd_vv_f32m8(vc, ve, vl);
            __riscv_vse32_v_f32m8(&b[i], vb, vl);

            vsum = __riscv_vfadd_vv_f32m8_tu(vsum, vsum, va, vl);
            vsum = __riscv_vfadd_vv_f32m8_tu(vsum, vsum, vb, vl);
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);
        dummy(a, b, c, d, e, aa, bb, cc, sum);

    }

    BENCH_STOP(func_args);
    return sum;
#else  /* staged scalar source */
    real_t sum;
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        sum = 0.;
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = c[i] + d[i];
            sum += a[i];
            b[i] = c[i] + e[i];
            sum += b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }

    BENCH_STOP(func_args);
    return sum;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s319");
}

// %3.1

real_t s3110_ref(struct args_t * func_args)
{

//    reductions
//    if to max with index reductio 2 dimensions

    initialise_arrays("s3110");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int xindex, yindex;
    real_t max, chksum;

    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        max = aa[(0)][0];
        xindex = 0;
        yindex = 0;

        for (int i = 0; i < LEN_2D; i++) {
            size_t n = LEN_2D;
            size_t vl;
            size_t vlmax = __riscv_vsetvlmax_e32m8();
            vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8(aa[i][0], vlmax);

            for (size_t j = 0; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t va = __riscv_vle32_v_f32m8(&aa[i][j], vl);
                vmax = __riscv_vfmax_vv_f32m8_tu(vmax, vmax, va, vl);
            }

            vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(aa[i][0], 1);
            vfloat32m1_t vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);
            real_t row_max = __riscv_vfmv_f_s_f32m1_f32(vred);

            int y_row = 0;
            for (size_t j = 0; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t va = __riscv_vle32_v_f32m8(&aa[i][j], vl);
                vbool4_t mask = __riscv_vmfeq_vf_f32m8_b4(va, row_max, vl);
                long first = __riscv_vfirst_m_b4(mask, vl);
                if (first >= 0) {
                    y_row = (int)(j + (size_t)first);
                    break;
                }
            }

            if (row_max > max) {
                max = row_max;
                xindex = i;
                yindex = y_row;
            }
        }
        chksum = max + (real_t) xindex + (real_t) yindex;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }

    BENCH_STOP(func_args);
    return max + xindex+1 + yindex+1;
#else  /* staged scalar source */
    int xindex, yindex;
    real_t max, chksum;
    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        max = aa[(0)][0];
        xindex = 0;
        yindex = 0;
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                if (aa[i][j] > max) {
                    max = aa[i][j];
                    xindex = i;
                    yindex = j;
                }
            }
        }
        chksum = max + (real_t) xindex + (real_t) yindex;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }

    BENCH_STOP(func_args);
    return max + xindex+1 + yindex+1;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s3110");
}

real_t s13110_ref(struct args_t * func_args)
{

//    reductions
//    max reduction, 2 dimensions (no index) -- distinct from s3110's argmax
// [TSVC RVV] differs from TSVC_2:
//   TSVC_2's s13110 is a duplicate of s3110; this repo uses a distinct 2D max-only
//   reduction (matching the "max reduction, no index" label).

    initialise_arrays("s13110");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t max, chksum;
    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        max = aa[0][0];
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8(max, vlmax);
        for (int i = 0; i < LEN_2D; i++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t j = 0; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);
                vfloat32m8_t va = __riscv_vle32_v_f32m8(&aa[i][j], vl);
                vmax = __riscv_vfmax_vv_f32m8_tu(vmax, vmax, va, vl);
            }
        }
        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(aa[0][0], 1);
        vfloat32m1_t vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);
        max = __riscv_vfmv_f_s_f32m1_f32(vred);
        chksum = max;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }
    BENCH_STOP(func_args);
    return max;
#else  /* staged scalar source */
    real_t max, chksum;
    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        max = aa[0][0];
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                if (aa[i][j] > max) {
                    max = aa[i][j];
                }
            }
        }
        chksum = max;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }
    BENCH_STOP(func_args);
    return max;
#endif
}

// %3.1

real_t s3111_ref(struct args_t * func_args)
{

//    reductions
//    conditional sum reduction

    initialise_arrays("s3111");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t sum;
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        sum = 0.0f;
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vbool4_t mask = __riscv_vmfgt_vf_f32m8_b4(va, 0.0f, vl);
            vsum = __riscv_vfadd_vv_f32m8_tumu(mask, vsum, vsum, va, vl);
        }
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);

        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }

    BENCH_STOP(func_args);
    return sum;
#else  /* staged scalar source */
    real_t sum;
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        sum = 0.;
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] > (real_t)0.) {
                sum += a[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }

    BENCH_STOP(func_args);
    return sum;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s3111");
}

// %3.1

real_t s3112_ref(struct args_t * func_args)
{

// %3.1

    initialise_arrays("s3112");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t carries[LEN_1D / 32 + 1];

    real_t sum = 0.0f;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;

        size_t nchunks = 0;
        real_t carry = 0.0f;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            carries[nchunks++] = carry;
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t vchunk = __riscv_vfredusum_vs_f32m8_f32m1(va, vzero, vl);
            carry += __riscv_vfmv_f_s_f32m1_f32(vchunk);
        }
        sum = carry;

        size_t chunk = 0;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);

            vfloat32m8_t vzero = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            for (size_t s = 1; s < vl; s *= 2) {
                vfloat32m8_t va_slid = __riscv_vslideup_vx_f32m8(vzero, va, s, vl);
                va = __riscv_vfadd_vv_f32m8(va, va_slid, vl);
            }

            va = __riscv_vfadd_vf_f32m8(va, carries[chunk++], vl);
            __riscv_vse32_v_f32m8(&b[i], va, vl);
        }

        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }

    BENCH_STOP(func_args);
    return sum;
#else  /* staged scalar source */
    real_t sum;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        sum = (real_t)0.0;
        for (int i = 0; i < LEN_1D; i++) {
            sum += a[i];
            b[i] = sum;
        }
        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }

    BENCH_STOP(func_args);
    return sum;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s3112");
}

real_t s3113_ref(struct args_t * func_args)
{

//    reductions
//    maximum of absolute value

    initialise_arrays("s3113");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t max;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++){
        max = ABS(a[0]);
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vmax = __riscv_vfmv_v_f_f32m8(max, vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vabs_a = __riscv_vfsgnjx_vv_f32m8(va, va, vl);
            vmax = __riscv_vfmax_vv_f32m8_tu(vmax, vmax, vabs_a, vl);
        }

        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(max, 1);
        vfloat32m1_t vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);
        max = __riscv_vfmv_f_s_f32m1_f32(vred);
        dummy(a, b, c, d, e, aa, bb, cc, max);
    }

    BENCH_STOP(func_args);
    return max;
#else  /* staged scalar source: distance-0 -- the max-abs reduction is a vectorizer IDIOM (vfredmax)
          that clang auto-recognizes from the type-generic if-form under fast-math (base emits
          vfmax.vv + vfredmax.vs). There is no C-expressible enabling transform (idiom recognition is
          the vectorizer's job), so no stage; the if-form is kept type-generic (works for float AND
          double via ABS/real_t). */
    real_t max;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        max = ABS(a[0]);
        for (int i = 0; i < LEN_1D; i++) {
            if ((ABS(a[i])) > max) {
                max = ABS(a[i]);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, max);
    }

    BENCH_STOP(func_args);
    return max;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s3113");
}

// %3.2

real_t s321_ref(struct args_t * func_args)
{

//    recurrences
//    first order linear recurrence

    initialise_arrays("s321");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        real_t carry = a[0];
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);

            vfloat32m4_t vacc = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vcoef = __riscv_vle32_v_f32m4(&b[i], vl);

            for (size_t s = 1; s < vl; s *= 2) {
                vfloat32m4_t vzero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                vfloat32m4_t vone = __riscv_vfmv_v_f_f32m4(1.0f, vl);
                vfloat32m4_t vacc_slid = __riscv_vslideup_vx_f32m4(vzero, vacc, s, vl);
                vfloat32m4_t vcoef_slid = __riscv_vslideup_vx_f32m4(vone, vcoef, s, vl);

                vacc = __riscv_vfmacc_vv_f32m4(vacc, vcoef, vacc_slid, vl);
                vcoef = __riscv_vfmul_vv_f32m4(vcoef, vcoef_slid, vl);
            }

            vfloat32m4_t vres = __riscv_vfmacc_vf_f32m4(vacc, carry, vcoef, vl);
            __riscv_vse32_v_f32m4(&a[i], vres, vl);

            vfloat32m4_t vlast = __riscv_vslidedown_vx_f32m4(vres, vl - 1, vl);
            carry = __riscv_vfmv_f_s_f32m4_f32(vlast);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D; i++) {
            a[i] += a[i-1] * b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s321");
}

// %3.2

real_t s322_ref(struct args_t * func_args)
{

//    recurrences
//    second order linear recurrence

    initialise_arrays("s322");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        real_t prev0 = a[1];
        real_t prev1 = a[0];
        size_t n = LEN_1D;
        size_t vl;

        for (size_t i = 2; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m2(n - i);
            real_t prev0_in = prev0;

            vfloat32m2_t va = __riscv_vle32_v_f32m2(&a[i], vl);
            vfloat32m2_t vb = __riscv_vle32_v_f32m2(&b[i], vl);
            vfloat32m2_t vc = __riscv_vle32_v_f32m2(&c[i], vl);
            vfloat32m2_t va0 = va;
            vfloat32m2_t va1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            vfloat32m2_t vm00 = vb;
            vfloat32m2_t vm01 = vc;
            vfloat32m2_t vm10 = __riscv_vfmv_v_f_f32m2(1.0f, vl);
            vfloat32m2_t vm11 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

            vfloat32m2_t vzero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            vfloat32m2_t vone = __riscv_vfmv_v_f_f32m2(1.0f, vl);
            for (size_t s = 1; s < vl; s *= 2) {
                vfloat32m2_t va0_slid = __riscv_vslideup_vx_f32m2(vzero, va0, s, vl);
                vfloat32m2_t va1_slid = __riscv_vslideup_vx_f32m2(vzero, va1, s, vl);

                vfloat32m2_t vm00_slid = __riscv_vslideup_vx_f32m2(vone, vm00, s, vl);
                vfloat32m2_t vm01_slid = __riscv_vslideup_vx_f32m2(vzero, vm01, s, vl);
                vfloat32m2_t vm10_slid = __riscv_vslideup_vx_f32m2(vzero, vm10, s, vl);
                vfloat32m2_t vm11_slid = __riscv_vslideup_vx_f32m2(vone, vm11, s, vl);

                vfloat32m2_t va0_new = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(va0, vm00, va0_slid, vl), vm01, va1_slid, vl);
                vfloat32m2_t va1_new = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(va1, vm10, va0_slid, vl), vm11, va1_slid, vl);

                vfloat32m2_t vm00_new = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(vm00, vm00_slid, vl), vm01, vm10_slid, vl);
                vfloat32m2_t vm01_new = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(vm00, vm01_slid, vl), vm01, vm11_slid, vl);
                vfloat32m2_t vm10_new = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(vm10, vm00_slid, vl), vm11, vm10_slid, vl);
                vfloat32m2_t vm11_new = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(vm10, vm01_slid, vl), vm11, vm11_slid, vl);

                va0 = va0_new; va1 = va1_new;
                vm00 = vm00_new; vm01 = vm01_new;
                vm10 = vm10_new; vm11 = vm11_new;
            }
            vfloat32m2_t vres = __riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2(va0, prev0, vm00, vl), prev1, vm01, vl);
            __riscv_vse32_v_f32m2(&a[i], vres, vl);

            prev0 = a[i + vl - 1];
            prev1 = (vl >= 2) ? a[i + vl - 2] : prev0_in;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 2; i < LEN_1D; i++) {
            a[i] = a[i] + a[i - 1] * b[i] + a[i - 2] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s322");
}
// %3.2

real_t s323_ref(struct args_t * func_args)
{

//    recurrences
//    coupled recurrence

    initialise_arrays("s323");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        real_t carry = b[0];
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 1; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);

            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);

            vfloat32m4_t vsum = __riscv_vfadd_vv_f32m4(vd, ve, vl);
            vsum = __riscv_vfmul_vv_f32m4(vc, vsum, vl);

            for (size_t s = 1; s < vl; s *= 2) {
                vfloat32m4_t vzero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                vfloat32m4_t vsum_slid = __riscv_vslideup_vx_f32m4(vzero, vsum, s, vl);
                vsum = __riscv_vfadd_vv_f32m4(vsum, vsum_slid, vl);
            }

            vfloat32m4_t vb_new = __riscv_vfadd_vf_f32m4(vsum, carry, vl);

            vfloat32m4_t vcarry = __riscv_vfmv_v_f_f32m4(carry, vl);
            vfloat32m4_t vb_shift = __riscv_vslideup_vx_f32m4(vcarry, vb_new, 1, vl);
            vfloat32m4_t va_new = __riscv_vfmacc_vv_f32m4(vb_shift, vc, vd, vl);

            __riscv_vse32_v_f32m4(&b[i], vb_new, vl);
            __riscv_vse32_v_f32m4(&a[i], va_new, vl);

            vfloat32m4_t vlast = __riscv_vslidedown_vx_f32m4(vb_new, vl - 1, vl);
            carry = __riscv_vfmv_f_s_f32m4_f32(vlast);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 1; i < LEN_1D; i++) {
            a[i] = b[i-1] + c[i] * d[i];
            b[i] = a[i] + c[i] * e[i];
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s323");
}

real_t s331_ref(struct args_t * func_args)
{

//    search loops
//    if to last-1

    initialise_arrays("s331");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int j;
    real_t chksum;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        j = -1;
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vint32m8_t vj = __riscv_vmv_v_x_i32m8(-1, vlmax);
        vint32m8_t vidx = __riscv_vreinterpret_v_u32m8_i32m8(__riscv_vid_v_u32m8(vlmax));
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vbool4_t mask = __riscv_vmflt_vf_f32m8_b4(va, 0.0f, vl);
            vj = __riscv_vmerge_vvm_i32m8_tu(vj, vj, vidx, mask, vl);
            vidx = __riscv_vadd_vx_i32m8(vidx, (int32_t)vl, vlmax);
        }
        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(-1, 1);
        vint32m1_t vred = __riscv_vredmax_vs_i32m8_i32m1(vj, vinit, vlmax);
        j = __riscv_vmv_x_s_i32m1_i32(vred);
        chksum = (real_t) j;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }

    BENCH_STOP(func_args);
    return j+1;
#else  /* staged scalar source */
    int j;
    real_t chksum;
#if TRANSFORM_STAGE >= 1  /* stage 1: cond-index-reduction */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        j = -1;
        for (int i = 0; i < LEN_1D; i++) {
            int cand = (a[i] < (real_t)0.) ? i : -1;
            j = (cand > j) ? cand : j;
        }
        chksum = (real_t) j;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        j = -1;
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] < (real_t)0.) {
                j = i;
            }
        }
        chksum = (real_t) j;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }
#endif

    BENCH_STOP(func_args);
    return j+1;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s331");
}

real_t s332_ref(struct args_t * func_args)
{

//    search loops
//    first value greater than threshold

    initialise_arrays("s332");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int t = *(int*)func_args->arg_info;

    int index;
    real_t value;
    real_t chksum;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        index = -2;
        value = -1.;
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vbool4_t mask = __riscv_vmfgt_vf_f32m8_b4(va, (real_t)t, vl);
            long first = __riscv_vfirst_m_b4(mask, vl);
            if (first != -1) {
                index = (int)(i + (size_t)first);
                vfloat32m8_t va_hit = __riscv_vslidedown_vx_f32m8(va, first, vl);
                value = __riscv_vfmv_f_s_f32m8_f32(va_hit);
                break;
            }
        }
        chksum = value + (real_t) index;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }

    BENCH_STOP(func_args);
    return value;
#else  /* staged scalar source */
    int t = *(int*)func_args->arg_info;

    int index;
    real_t value;
    real_t chksum;
#if TRANSFORM_STAGE >= 1  /* stage 1: exit-conversion */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        index = -2;
        value = -1.;
        int i;
        for (i = 0; i < LEN_1D; i++) {
            if (a[i] > t) break;
        }
        if (i < LEN_1D) {
            index = i;
            value = a[i];
        }
        chksum = value + (real_t) index;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        index = -2;
        value = -1.;
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] > t) {
                index = i;
                value = a[i];
                goto L20;
            }
        }
L20:
        chksum = value + (real_t) index;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }
#endif

    BENCH_STOP(func_args);
    return value;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s332");
}

// %3.4

real_t s341_ref(struct args_t * func_args)
{

//    packing
//    pack positive values

    initialise_arrays("s341");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t j = 0;
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vbool4_t mask = __riscv_vmfgt_vf_f32m8_b4(vb, 0.0f, vl);
            vfloat32m8_t vpacked = __riscv_vcompress_vm_f32m8(vb, mask, vl);
            size_t npacked = __riscv_vcpop_m_b4(mask, vl);
            __riscv_vse32_v_f32m8(&a[j], vpacked, npacked);
            j += npacked;
        }
        dummy(a, b, c, d, e, aa, bb, cc, (real_t)0.);
    }
#else  /* staged scalar source */
    int j;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        j = -1;
        for (int i = 0; i < LEN_1D; i++) {
            if (b[i] > (real_t)0.) {
                j++;
                a[j] = b[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s341");
}

// %3.4

real_t s342_ref(struct args_t * func_args)
{

//    packing
//    unpacking

    initialise_arrays("s342");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        uint32_t j = 0;
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);

            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vbool8_t mask = __riscv_vmfgt_vf_f32m4_b8(va, 0.0f, vl);
            size_t npacked = __riscv_vcpop_m_b8(mask, vl);

            vuint32m4_t vzero = __riscv_vmv_v_x_u32m4(0, vl);
            vuint32m4_t vrank = __riscv_viota_m_u32m4(mask, vl);
            vuint32m4_t vidx = __riscv_vadd_vx_u32m4(vrank, j, vl);
            vidx = __riscv_vmerge_vvm_u32m4(vzero, vidx, mask, vl);

            vuint32m4_t vidx_bytes = __riscv_vsll_vx_u32m4(vidx, 2, vl);
            vfloat32m4_t vb = __riscv_vluxei32_v_f32m4(&b[0], vidx_bytes, vl);

            vfloat32m4_t vres = __riscv_vmerge_vvm_f32m4(va, vb, mask, vl);
            __riscv_vse32_v_f32m4(&a[i], vres, vl);

            j += (uint32_t)npacked;
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

#else  /* staged scalar source */
    int j = 0;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        j = -1;
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] > (real_t)0.) {
                j++;
                a[i] = b[j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s342");
}

// %3.4

real_t s343_ref(struct args_t * func_args)
{

//    packing
//    pack 2-d array into one dimension

    initialise_arrays("s343");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    const ptrdiff_t stride = (ptrdiff_t)(LEN_2D * sizeof(real_t));

    for (int nl = 0; nl < 10*(BENCH_ITERS(1, 2)); nl++) {
        size_t out = 0;

        for (int i = 0; i < LEN_2D; i++) {
            size_t n = LEN_2D;
            size_t vl;
            for (size_t j = 0; j < n; j += vl) {
                vl = __riscv_vsetvl_e32m8(n - j);

                vfloat32m8_t vaa = __riscv_vlse32_v_f32m8(&aa[j][i], stride, vl);
                vfloat32m8_t vbb = __riscv_vlse32_v_f32m8(&bb[j][i], stride, vl);

                vbool4_t mask = __riscv_vmfgt_vf_f32m8_b4(vbb, 0.0f, vl);
                vfloat32m8_t vpacked = __riscv_vcompress_vm_f32m8(vaa, mask, vl);
                size_t npacked = __riscv_vcpop_m_b4(mask, vl);

                __riscv_vse32_v_f32m8(&flat_2d_array[out], vpacked, npacked);
                out += npacked;
            }
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int k;
    for (int nl = 0; nl < 10*(BENCH_ITERS(1, 2)); nl++) {
        k = -1;
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                if (bb[j][i] > (real_t)0.) {
                    k++;
                    flat_2d_array[k] = aa[j][i];
                }
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s343");
}

// %3.5

real_t s351_ref(struct args_t * func_args)
{

//    loop rerolling
//    unrolled saxpy

    initialise_arrays("s351");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t alpha = c[0];
    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            va = __riscv_vfmacc_vf_f32m8(va, alpha, vb, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    real_t alpha = c[0];
#if TRANSFORM_STAGE >= 1  /* stage 1: reroll */
    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += alpha * b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        for (int i = 0; i < LEN_1D; i += 5) {
            a[i] += alpha * b[i];
            a[i + 1] += alpha * b[i + 1];
            a[i + 2] += alpha * b[i + 2];
            a[i + 3] += alpha * b[i + 3];
            a[i + 4] += alpha * b[i + 4];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s351");
}

real_t s1351_ref(struct args_t * func_args)
{

//    induction pointer recognition

    initialise_arrays("s1351");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vc, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        real_t* __restrict__ A = a;
        real_t* __restrict__ B = b;
        real_t* __restrict__ C = c;
        for (int i = 0; i < LEN_1D; i++) {
            *A = *B+*C;
            A++;
            B++;
            C++;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1351");
}

// %3.5

real_t s352_ref(struct args_t * func_args)
{

//    loop rerolling
//    unrolled dot product

    initialise_arrays("s352");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t dot = 0.;
    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vsum = __riscv_vfmacc_vv_f32m8_tu(vsum, va, vb, vl);
        }
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);
        dot = __riscv_vfmv_f_s_f32m1_f32(vred);
        dummy(a, b, c, d, e, aa, bb, cc, dot);
    }

    BENCH_STOP(func_args);
    return dot;
#else  /* staged scalar source */
    real_t dot;
#if TRANSFORM_STAGE >= 1  /* stage 1: reroll */
    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        dot = (real_t)0.;
        for (int i = 0; i < LEN_1D; i++) {
            dot += a[i] * b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, dot);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        dot = (real_t)0.;
        for (int i = 0; i < LEN_1D; i += 5) {
            dot = dot + a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2]
                * b[i + 2] + a[i + 3] * b[i + 3] + a[i + 4] * b[i + 4];
        }
        dummy(a, b, c, d, e, aa, bb, cc, dot);
    }
#endif

    BENCH_STOP(func_args);
    return dot;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s352");
}

// %3.5
real_t s353_ref(struct args_t * func_args)
{

//    loop rerolling
//    unrolled sparse saxpy

    initialise_arrays("s353");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int * __restrict__ ip = func_args->arg_info;

    real_t alpha = c[0];
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vuint32m8_t vidx = __riscv_vle32_v_u32m8((uint32_t *)&ip[i], vl);
            vuint32m8_t vidx_bytes = __riscv_vsll_vx_u32m8(vidx, 2, vl);
            vfloat32m8_t vb = __riscv_vloxei32_v_f32m8(b, vidx_bytes, vl);
            va = __riscv_vfmacc_vf_f32m8(va, alpha, vb, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int * __restrict__ ip = func_args->arg_info;

    real_t alpha = c[0];
#if TRANSFORM_STAGE >= 1  /* stage 1: reroll */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += alpha * b[ip[i]];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i += 5) {
            a[i] += alpha * b[ip[i]];
            a[i + 1] += alpha * b[ip[i + 1]];
            a[i + 2] += alpha * b[ip[i + 2]];
            a[i + 3] += alpha * b[ip[i + 3]];
            a[i + 4] += alpha * b[ip[i + 4]];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s353");
}

// %4.1
// %4.2

real_t s421_ref(struct args_t * func_args)
{

//    storage classes and equivalencing
//    equivalence- no overlap

    initialise_arrays("s421");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    xx = flat_2d_array;

    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        yy = xx;

        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vyy = __riscv_vle32_v_f32m8(&yy[i + 1], vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vxx = __riscv_vfadd_vv_f32m8(vyy, va, vl);
            __riscv_vse32_v_f32m8(&xx[i], vxx, vl);
        }

        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#else  /* staged scalar source */
    xx = flat_2d_array;

    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        yy = xx;
        for (int i = 0; i < LEN_1D - 1; i++) {
            xx[i] = yy[i+1] + a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s421");
}

real_t s1421_ref(struct args_t * func_args)
{

//    storage classes and equivalencing
//    equivalence- no overlap

    initialise_arrays("s1421");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    xx = &b[LEN_1D/2];

    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        size_t n = LEN_1D / 2;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vxx = __riscv_vle32_v_f32m8(&xx[i], vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vfadd_vv_f32m8(vxx, va, vl);
            __riscv_vse32_v_f32m8(&b[i], vb, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#else  /* staged scalar source */
    xx = &b[LEN_1D/2];

    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        for (int i = 0; i < LEN_1D/2; i++) {
            b[i] = xx[i] + a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s1421");
}

// %4.2

real_t s422_ref(struct args_t * func_args)
{

//    storage classes and equivalencing
//    common and equivalence statement

    initialise_arrays("s422");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    xx = flat_2d_array + 4;

    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vflat = __riscv_vle32_v_f32m8(&flat_2d_array[i + 8], vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vxx = __riscv_vfadd_vv_f32m8(vflat, va, vl);
            __riscv_vse32_v_f32m8(&xx[i], vxx, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    xx = flat_2d_array + 4;

    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            xx[i] = flat_2d_array[i + 8] + a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s422");
}

// %4.2

real_t s423_ref(struct args_t * func_args)
{

//    storage classes and equivalencing
//    common and equivalenced variables - with anti-dependence

    initialise_arrays("s423");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int off = 64;
    xx = flat_2d_array + off;

    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t n = LEN_1D - 1;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vxx = __riscv_vle32_v_f32m8(&xx[i], vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vxx, va, vl);
            __riscv_vse32_v_f32m8(&flat_2d_array[i + 1], vres, vl);
        }

        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#else  /* staged scalar source */
    int vl = 64;
    xx = flat_2d_array + vl;

    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D - 1; i++) {
            flat_2d_array[i+1] = xx[i] + a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s423");
}

// %4.2

real_t s424_ref(struct args_t * func_args)
{

//    storage classes and equivalencing
//    common and equivalenced variables - overlap
// [TSVC RVV] overlap distance 64 (xx = flat+63, writes xx[i+1] over flat[i] reads): cap the strip
//   at 64 elements (also <= vlmax) so each strip's reads complete before its writes overlap them;
//   vsetvl hoisted, scalar-free tail strip.

    initialise_arrays("s424");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int off = 63;
    xx = flat_2d_array + off;

    for (int nl = 0; nl < BENCH_ITERS(1, 4); nl++) {
        size_t n = LEN_1D - 1;
        size_t strip = __riscv_vsetvl_e32m8(64);
        size_t i = 0;
        for (; i + strip <= n; i += strip) {
            vfloat32m8_t vflat = __riscv_vle32_v_f32m8(&flat_2d_array[i], strip);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], strip);
            __riscv_vse32_v_f32m8(&xx[i + 1], __riscv_vfadd_vv_f32m8(vflat, va, strip), strip);
        }
        if (i < n) {
            size_t vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vflat = __riscv_vle32_v_f32m8(&flat_2d_array[i], vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            __riscv_vse32_v_f32m8(&xx[i + 1], __riscv_vfadd_vv_f32m8(vflat, va, vl), vl);
        }

        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#else  /* staged scalar source */
    int vl = 63;
    xx = flat_2d_array + vl;

    for (int nl = 0; nl < BENCH_ITERS(1, 4); nl++) {
        for (int i = 0; i < LEN_1D - 1; i++) {
            xx[i+1] = flat_2d_array[i] + a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s424");
}

// %4.3

real_t s431_ref(struct args_t * func_args)
{

//    parameters
//    parameter statement

    initialise_arrays("s431");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            va = __riscv_vfadd_vv_f32m8(va, vb, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int k1=1;
    int k2=2;
    int k=2*k1-k2;

    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = a[i+k] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s431");
}

// %4.4

real_t s441_ref(struct args_t * func_args)
{

//    non-logical if's
//    arithmetic if

    initialise_arrays("s441");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vbool8_t m_neg = __riscv_vmflt_vf_f32m4_b8(vd, 0., vl);
            vfloat32m4_t va_neg = __riscv_vfmacc_vv_f32m4(va, vb, vc, vl);
            __riscv_vse32_v_f32m4_m(m_neg, &a[i], va_neg, vl);
            vbool8_t m_zero = __riscv_vmfeq_vf_f32m4_b8(vd, 0., vl);
            vfloat32m4_t va_zero = __riscv_vfmacc_vv_f32m4(va, vb, vb, vl);
            __riscv_vse32_v_f32m4_m(m_zero, &a[i], va_zero, vl);
            vbool8_t m_pos = __riscv_vmfgt_vf_f32m4_b8(vd, 0., vl);
            vfloat32m4_t va_pos = __riscv_vfmacc_vv_f32m4(va, vc, vc, vl);
            __riscv_vse32_v_f32m4_m(m_pos, &a[i], va_pos, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (d[i] < (real_t)0.) {
                a[i] += b[i] * c[i];
            } else if (d[i] == (real_t)0.) {
                a[i] += b[i] * b[i];
            } else {
                a[i] += c[i] * c[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s441");
}

// %4.4

real_t s442_ref(struct args_t * func_args)
{

//    non-logical if's
//    computed goto

    initialise_arrays("s442");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[i], vl);
            vint32m4_t vindx = __riscv_vle32_v_i32m4(&indx[i], vl);
            vbool8_t mask = __riscv_vmseq_vx_i32m4_b8(vindx, 1, vl);
            vfloat32m4_t vres = __riscv_vfmacc_vv_f32m4(va, vb, vb, vl);
            __riscv_vse32_v_f32m4_m(mask, &a[i], vres, vl);
            mask = __riscv_vmseq_vx_i32m4_b8(vindx, 2, vl);
            vres = __riscv_vfmacc_vv_f32m4(va, vc, vc, vl);
            __riscv_vse32_v_f32m4_m(mask, &a[i], vres, vl);
            mask = __riscv_vmseq_vx_i32m4_b8(vindx, 3, vl);
            vres = __riscv_vfmacc_vv_f32m4(va, vd, vd, vl);
            __riscv_vse32_v_f32m4_m(mask, &a[i], vres, vl);
            mask = __riscv_vmseq_vx_i32m4_b8(vindx, 4, vl);
            vres = __riscv_vfmacc_vv_f32m4(va, ve, ve, vl);
            __riscv_vse32_v_f32m4_m(mask, &a[i], vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: if-conversion */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (indx[i] == 2) {
                a[i] += c[i] * c[i];
            } else if (indx[i] == 3) {
                a[i] += d[i] * d[i];
            } else if (indx[i] == 4) {
                a[i] += e[i] * e[i];
            } else {
                a[i] += b[i] * b[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            switch (indx[i]) {
                case 1:  goto L15;
                case 2:  goto L20;
                case 3:  goto L30;
                case 4:  goto L40;
            }
L15:
            a[i] += b[i] * b[i];
            goto L50;
L20:
            a[i] += c[i] * c[i];
            goto L50;
L30:
            a[i] += d[i] * d[i];
            goto L50;
L40:
            a[i] += e[i] * e[i];
L50:
            ;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s442");
}

// %4.4

real_t s443_ref(struct args_t * func_args)
{

//    non-logical if's
//    arithmetic if

    initialise_arrays("s443");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vbool8_t m_nonpos = __riscv_vmfle_vf_f32m4_b8(vd, 0, vl);
            vbool8_t m_pos = __riscv_vmnot_m_b8(m_nonpos, vl);
            vfloat32m4_t va_le = __riscv_vfmacc_vv_f32m4(va, vb, vc, vl);
            __riscv_vse32_v_f32m4_m(m_nonpos, &a[i], va_le, vl);
            vfloat32m4_t va_gt = __riscv_vfmacc_vv_f32m4(va, vb, vb, vl);
            __riscv_vse32_v_f32m4_m(m_pos, &a[i], va_gt, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (d[i] <= (real_t)0.) {
                goto L20;
            } else {
                goto L30;
            }
L20:
            a[i] += b[i] * c[i];
            goto L50;
L30:
            a[i] += b[i] * b[i];
L50:
            ;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s443");
}

// %4.5

real_t s451_ref(struct args_t * func_args)
{

//    intrinsic functions
//    intrinsics

    initialise_arrays("s451");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
#ifdef USE_SLEEF
    extern vfloat32m2_t Sleef_sinfx_u10rvvm2(vfloat32m2_t);
    extern vfloat32m2_t Sleef_cosfx_u10rvvm2(vfloat32m2_t);
    for (int nl = 0; nl < BENCH_ITERS(1, 5); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m2(n - i);
            vfloat32m2_t vb = __riscv_vle32_v_f32m2(&b[i], vl);
            vfloat32m2_t vc = __riscv_vle32_v_f32m2(&c[i], vl);
            vfloat32m2_t vsin = Sleef_sinfx_u10rvvm2(vb);
            vfloat32m2_t vcos = Sleef_cosfx_u10rvvm2(vc);
            __riscv_vse32_v_f32m2(&a[i], __riscv_vfadd_vv_f32m2(vsin, vcos, vl), vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 5); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = sinf(b[i]) + cosf(c[i]);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 5); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = sinf(b[i]) + cosf(c[i]);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s451");
}

// %4.5

real_t s452_ref(struct args_t * func_args)
{

//    intrinsic functions
//    seq function

    initialise_arrays("s452");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);

            vuint32m8_t vid = __riscv_vid_v_u32m8(vl);
            vuint32m8_t vidx = __riscv_vadd_vx_u32m8(vid, (uint32_t)i + 1, vl);
            vfloat32m8_t viv = __riscv_vfcvt_f_xu_v_f32m8(vidx, vl);

            vfloat32m8_t va = __riscv_vfmacc_vv_f32m8(vb, vc, viv, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = b[i] + c[i] * (real_t) (i+1);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s452");
}

// %4.5

real_t s453_ref(struct args_t * func_args)
{

//    induction varibale recognition

    initialise_arrays("s453");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);

            vuint32m8_t vid = __riscv_vid_v_u32m8(vl);
            vuint32m8_t vidx = __riscv_vadd_vx_u32m8(vid, (uint32_t)i + 1, vl);
            vidx = __riscv_vsll_vx_u32m8(vidx, 1, vl);
            vfloat32m8_t viv = __riscv_vfcvt_f_xu_v_f32m8(vidx, vl);

            vfloat32m8_t va = __riscv_vfmul_vv_f32m8(viv, vb, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: iv-substitution */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            real_t s = (real_t)(2 * (i + 1));
            a[i] = s * b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    real_t s;

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        s = 0.;
        for (int i = 0; i < LEN_1D; i++) {
            s += (real_t)2.;
            a[i] = s * b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s453");
}

// %4.7

int s471s_ref(void)
{
// --  dummy subroutine call made in s471
    return 0;
}

real_t s471_ref(struct args_t * func_args){

//    call statements

    initialise_arrays("s471");
    BENCH_START(func_args);

#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[i], vl);

            vfloat32m8_t vx = __riscv_vfmacc_vv_f32m8(vb, vd, vd, vl);
            __riscv_vse32_v_f32m8(&x[i], vx, vl);

            vfloat32m8_t vb_new = __riscv_vfmacc_vv_f32m8(vc, vd, ve, vl);
            __riscv_vse32_v_f32m8(&b[i], vb_new, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: inline */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            x[i] = b[i] + d[i] * d[i];
            b[i] = c[i] + d[i] * e[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* stage 0: as-written (opaque call between statements) */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            x[i] = b[i] + d[i] * d[i];
            s471s();
            b[i] = c[i] + d[i] * e[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif

    BENCH_STOP(func_args);
    return calc_checksum("s471");
}

// %4.8

real_t s481_ref(struct args_t * func_args)
{

//    non-local goto's
//    stop statement

    initialise_arrays("s481");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[i], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[i], vl);
            vbool8_t m_stop = __riscv_vmflt_vf_f32m4_b8(vd, 0, vl);
            vbool8_t m_before = __riscv_vmsbf_m_b8(m_stop, vl);
            vfloat32m4_t vres = __riscv_vfmacc_vv_f32m4(va, vb, vc, vl);
            __riscv_vse32_v_f32m4_m(m_before, &a[i], vres, vl);
            if (__riscv_vcpop_m_b8(m_stop, vl)) {
                exit (0);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: exit-conversion */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        int k = LEN_1D;
        for (int i = 0; i < LEN_1D; i++) {
            if (d[i] < (real_t)0.) { k = i; break; }
        }
        for (int i = 0; i < k; i++) {
            a[i] += b[i] * c[i];
        }
        if (k < LEN_1D) {
            exit (0);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (d[i] < (real_t)0.) {
                exit (0);
            }
            a[i] += b[i] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s481");
}

// %4.8

// %4.8
real_t s482_ref(struct args_t * func_args)
{

//    non-local goto's
//    other loop exit with code before exit

    initialise_arrays("s482");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vbool4_t m_stop = __riscv_vmfgt_vv_f32m8_b4(vc, vb, vl);
            vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
            if (__riscv_vcpop_m_b4(m_stop, vl)) {
                vbool4_t m_through = __riscv_vmsif_m_b4(m_stop, vl);
                __riscv_vse32_v_f32m8_m(m_through, &a[i], vres, vl);
                break;
            }
            __riscv_vse32_v_f32m8(&a[i], vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: exit-conversion */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        int i;
        for (i = 0; i < LEN_1D; i++) {
            if (c[i] > b[i]) break;
        }
        int lim = (i < LEN_1D) ? i + 1 : LEN_1D;
        for (int j = 0; j < lim; j++) {
            a[j] += b[j] * c[j];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: exit-conversion */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        int k = LEN_1D - 1;
        for (int i = 0; i < LEN_1D; i++) {
            if (c[i] > b[i]) { k = i; break; }
        }
        for (int i = 0; i <= k; i++) {
            a[i] += b[i] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += b[i] * c[i];
            if (c[i] > b[i]) break;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s482");
}

// %4.9

real_t s491_ref(struct args_t * func_args)
{

//    vector semantics
//    indirect addressing on lhs, store in sequence

    initialise_arrays("s491");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int * __restrict__ ip = func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);

            vuint32m8_t vidx = __riscv_vle32_v_u32m8((const uint32_t*)&ip[i], vl);
            vuint32m8_t vidx_bytes = __riscv_vsll_vx_u32m8(vidx, 2, vl);

            vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);
            __riscv_vsuxei32_v_f32m8(&a[0], vidx_bytes, vres, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int * __restrict__ ip = func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[ip[i]] = b[i] + c[i] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s491");
}

// %4.11

real_t s4112_ref(struct args_t * func_args)
{

//    indirect addressing
//    sparse saxpy

    initialise_arrays("s4112");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    struct{int * __restrict__ a;real_t b;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    real_t s = x->b;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        /* vlen256 + e32m1 -> vl = 8; LEN_1D divides evenly, no tail */
        size_t vl = __riscv_vsetvl_e32m1(n);

        /* indices for block 0; later blocks reuse the fault-only-first
           vector loaded by the prefetch stage below */
        vuint32m1_t vidx = __riscv_vle32_v_u32m1((const uint32_t*)&ip[0], vl);

        for (size_t i = 0; i < n; i += vl) {
            vuint32m1_t vidx_bytes = __riscv_vsll_vx_u32m1(vidx, 2, vl);

            /* load ip one block ahead with a fault-only-first load: ip is
               heap memory (memalign, common.c), so a plain load could fault
               past the end; vle32ff only needs element 0 mapped (on the
               final block that's the byte right after the allocation, i.e.
               heap metadata) and truncates vl instead of trapping beyond
               it. Then prefetch.r every next-block gather target straight
               from the register; final-block hints may be garbage but
               hints never fault. */
            size_t nvl;
            vuint32m1_t vnidx = __riscv_vle32ff_v_u32m1((const uint32_t*)&ip[i + vl], &nvl, vl);
#ifndef NO_PREFETCH  /* -DNO_PREFETCH builds the plain m1 gather (no hints) */
            prefetch_gather_vlen256_m1(b, vnidx);
#endif

            vfloat32m1_t va = __riscv_vle32_v_f32m1(&a[i], vl);
            vfloat32m1_t vb = __riscv_vluxei32_v_f32m1(b, vidx_bytes, vl);

            va = __riscv_vfmacc_vf_f32m1(va, s, vb, vl);
            __riscv_vse32_v_f32m1(&a[i], va, vl);

            vidx = vnidx;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    struct{int * __restrict__ a;real_t b;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    real_t s = x->b;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += b[ip[i]] * s;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s4112");
}

// %4.11

real_t s4113_ref(struct args_t * func_args)
{

//    indirect addressing
//    indirect addressing on rhs and lhs

    initialise_arrays("s4113");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int * __restrict__ ip = func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);

            vuint32m8_t vidx = __riscv_vle32_v_u32m8((const uint32_t*)&ip[i], vl);
            vuint32m8_t vidx_bytes = __riscv_vsll_vx_u32m8(vidx, 2, vl);

            vfloat32m8_t vb = __riscv_vluxei32_v_f32m8(b, vidx_bytes, vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vc, vl);

            __riscv_vsuxei32_v_f32m8(&a[0], vidx_bytes, va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int * __restrict__ ip = func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[ip[i]] = b[ip[i]] + c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s4113");
}

// %4.11

real_t s4114_ref(struct args_t * func_args)
{

//    indirect addressing
//    mix indirect addressing with variable lower and upper bounds

    initialise_arrays("s4114");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    struct{int * __restrict__ a;int b;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    int n1 = x->b;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = (size_t)(n1 - 1); i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);

            vuint32m8_t vidx = __riscv_vle32_v_u32m8((const uint32_t*)&ip[i], vl);
            vidx = __riscv_vrsub_vx_u32m8(vidx, LEN_1D, vl);
            vidx = __riscv_vsub_vx_u32m8(vidx, 1, vl);
            vuint32m8_t vidx_bytes = __riscv_vsll_vx_u32m8(vidx, 2, vl);

            vfloat32m8_t vc = __riscv_vluxei32_v_f32m8(&c[0], vidx_bytes, vl);
            vfloat32m8_t va = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    struct{int * __restrict__ a;int b;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    int n1 = x->b;

    int k;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = n1-1; i < LEN_1D; i++) {
            k = ip[i];
            a[i] = b[i] + c[LEN_1D-k+1-2] * d[i];
            k += 5;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s4114");
}

// %4.11

real_t s4115_ref(struct args_t * func_args)
{

//    indirect addressing
//    sparse dot product

    initialise_arrays("s4115");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int * __restrict__ ip = func_args->arg_info;

    real_t sum = 0.0f;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);

            vuint32m8_t vidx = __riscv_vle32_v_u32m8((const uint32_t*)&ip[i], vl);
            vuint32m8_t vidx_bytes = __riscv_vsll_vx_u32m8(vidx, 2, vl);

            vfloat32m8_t vb = __riscv_vluxei32_v_f32m8(&b[0], vidx_bytes, vl);

            vsum = __riscv_vfmacc_vv_f32m8_tu(vsum, va, vb, vl);
        }
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return sum;
#else  /* staged scalar source */
    int * __restrict__ ip = func_args->arg_info;

    real_t sum;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        sum = 0.;
        for (int i = 0; i < LEN_1D; i++) {
            sum += a[i] * b[ip[i]];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return sum;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s4115");
}

// %4.11

real_t s4116_ref(struct args_t * func_args)
{

//    indirect addressing
//    more complicated sparse sdot

    initialise_arrays("s4116");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    struct{int * __restrict__ a;int b;int c;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    int j = x->b;
    int inc = x->c;

    real_t sum = 0.0f;
    real_t *row = aa[j-1];

    for (int nl = 0; nl < BENCH_ITERS(100, 1); nl++) {
        size_t n = LEN_2D - 1;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[inc + i], vl);

            vuint32m8_t vidx = __riscv_vle32_v_u32m8((const uint32_t*)&ip[i], vl);
            vuint32m8_t vidx_bytes = __riscv_vsll_vx_u32m8(vidx, 2, vl);

            vfloat32m8_t vrow = __riscv_vluxei32_v_f32m8(row, vidx_bytes, vl);

            vsum = __riscv_vfmacc_vv_f32m8_tu(vsum, va, vrow, vl);
        }
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return sum;
#else  /* staged scalar source */
    struct{int * __restrict__ a;int b;int c;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    int j = x->b;
    int inc = x->c;

    real_t sum;
    int off;
    for (int nl = 0; nl < BENCH_ITERS(100, 1); nl++) {
        sum = 0.;
        for (int i = 0; i < LEN_2D-1; i++) {
            off = inc + i;
            sum += a[off] * aa[j-1][ip[i]];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return sum;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s4116");
}

// %4.11

real_t s4117_ref(struct args_t * func_args)
{

//    indirect addressing
//    seq function

    initialise_arrays("s4117");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D / 2;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m4(n - i);

            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[i], vl);
            vfloat32m4x2_t vb_pair = __riscv_vlseg2e32_v_f32m4x2(&b[2*i], vl);
            vfloat32m4x2_t vd_pair = __riscv_vlseg2e32_v_f32m4x2(&d[2*i], vl);
            vfloat32m4_t vb_even = __riscv_vget_v_f32m4x2_f32m4(vb_pair, 0);
            vfloat32m4_t vb_odd = __riscv_vget_v_f32m4x2_f32m4(vb_pair, 1);
            vfloat32m4_t vd_even = __riscv_vget_v_f32m4x2_f32m4(vd_pair, 0);
            vfloat32m4_t vd_odd = __riscv_vget_v_f32m4x2_f32m4(vd_pair, 1);

            vfloat32m4_t vres_even = __riscv_vfmacc_vv_f32m4(vb_even, vc, vd_even, vl);
            vfloat32m4_t vres_odd = __riscv_vfmacc_vv_f32m4(vb_odd, vc, vd_odd, vl);
            vfloat32m4x2_t vres_pair = __riscv_vcreate_v_f32m4x2(vres_even, vres_odd);
            __riscv_vsseg2e32_v_f32m4x2(&a[2*i], vres_pair, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = b[i] + c[i/2] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s4117");
}

// %4.12

real_t f_ref(real_t a, real_t b){
    return a*b;
}

real_t s4121_ref(struct args_t * func_args)
{

//    statement functions
//    elementwise multiplication

    initialise_arrays("s4121");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            va = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: inline */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) a[i] += b[i] * c[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += f(b[i],c[i]);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s4121");
}

// %5.1

real_t va_ref(struct args_t * func_args)
{

//    control loops
//    vector assignment

    initialise_arrays("va");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            __riscv_vse32_v_f32m8(&a[i], vb, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("va");
}

// %5.1

real_t vag_ref(struct args_t * func_args)
{

//    control loops
//    vector assignment, gather

    initialise_arrays("vag");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int * __restrict__ ip = func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vuint32m8_t vidx = __riscv_vle32_v_u32m8((uint32_t *)&ip[i], vl);
            vuint32m8_t vidx_bytes = __riscv_vsll_vx_u32m8(vidx, 2, vl);
            vfloat32m8_t vb = __riscv_vloxei32_v_f32m8(b, vidx_bytes, vl);
            __riscv_vse32_v_f32m8(&a[i], vb, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int * __restrict__ ip = func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = b[ip[i]];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("vag");
}

// %5.1

real_t vas_ref(struct args_t * func_args)
{

//    control loops
//    vector assignment, scatter

    initialise_arrays("vas");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int * __restrict__ ip = func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vuint32m8_t vidx = __riscv_vle32_v_u32m8((uint32_t *)&ip[i], vl);
            vuint32m8_t vidx_bytes = __riscv_vsll_vx_u32m8(vidx, 2, vl);
            __riscv_vsoxei32_v_f32m8(a, vidx_bytes, vb, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int * __restrict__ ip = func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[ip[i]] = b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("vas");
}

// %5.1

real_t vif_ref(struct args_t * func_args)
{

//    control loops
//    vector if

    initialise_arrays("vif");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vbool4_t mask = __riscv_vmfgt_vf_f32m8_b4(vb, 0.0f, vl);
            __riscv_vse32_v_f32m8_m(mask, &a[i], vb, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (b[i] > (real_t)0.) {
                a[i] = b[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("vif");
}

// %5.1

real_t vpv_ref(struct args_t * func_args)
{

//    control loops
//    vector plus vector

    initialise_arrays("vpv");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            va = __riscv_vfadd_vv_f32m8(va, vb, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("vpv");
}

// %5.1

real_t vtv_ref(struct args_t * func_args)
{

//    control loops
//    vector times vector

    initialise_arrays("vtv");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            va = __riscv_vfmul_vv_f32m8(va, vb, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] *= b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("vtv");
}

// %5.1

real_t vpvtv_ref(struct args_t * func_args)
{

//    control loops
//    vector plus vector times vector

    initialise_arrays("vpvtv");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            va = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += b[i] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("vpvtv");
}

// %5.1

real_t vpvts_ref(struct args_t * func_args)
{

//    control loops
//    vector plus vector times scalar
// [TSVC RVV] defective:
//   the scalar 's' is read with the wrong type (int bits of a float) -> wrong value.
//   a content defect, but it does not change the loop's structure (a control-baseline saxpy).

    initialise_arrays("vpvts");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t s = *(int*)func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            va = __riscv_vfmacc_vf_f32m8(va, s, vb, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    real_t s = *(int*)func_args->arg_info;

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += b[i] * s;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("vpvts");
}

// %5.1

real_t vpvpv_ref(struct args_t * func_args)
{

//    control loops
//    vector plus vector plus vector

    initialise_arrays("vpvpv");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            va = __riscv_vfadd_vv_f32m8(va, __riscv_vfadd_vv_f32m8(vb, vc, vl), vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += b[i] + c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("vpvpv");
}

// %5.1

real_t vtvtv_ref(struct args_t * func_args)
{

//    control loops
//    vector times vector times vector

    initialise_arrays("vtvtv");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            va = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vv_f32m8(va, vb, vl), vc, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = a[i] * b[i] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("vtvtv");
}

// %5.1

real_t vsumr_ref(struct args_t * func_args)
{

//    control loops
//    vector sum reduction

    initialise_arrays("vsumr");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t sum = 0.;
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vsum = __riscv_vfadd_vv_f32m8_tu(vsum, vsum, va, vl);
        }
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);
        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }

    BENCH_STOP(func_args);
    return sum;
#else  /* staged scalar source */
    real_t sum;
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        sum = 0.;
        for (int i = 0; i < LEN_1D; i++) {
            sum += a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }

    BENCH_STOP(func_args);
    return sum;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("vsumr");
}

// %5.1

real_t vdotr_ref(struct args_t * func_args)
{

//    control loops
//    vector dot product reduction

    initialise_arrays("vdotr");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t dot = 0.;
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t n = LEN_1D;
        size_t vl;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vsum = __riscv_vfmacc_vv_f32m8_tu(vsum, va, vb, vl);
        }
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);
        dot = __riscv_vfmv_f_s_f32m1_f32(vred);
        dummy(a, b, c, d, e, aa, bb, cc, dot);
    }

    BENCH_STOP(func_args);
    return dot;
#else  /* staged scalar source */
    real_t dot;
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        dot = 0.;
        for (int i = 0; i < LEN_1D; i++) {
            dot += a[i] * b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, dot);
    }

    BENCH_STOP(func_args);
    return dot;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("vdotr");
}

// %5.1

real_t vbor_ref(struct args_t * func_args)
{

//    control loops
//    basic operations rates, isolate arithmetic from memory traffic
// [TSVC RVV] factored, but on independent chains for ILP (op-count parity with autovec but a
//   much shorter critical path -- serializing this hurt the board):
//   sdef = de+df+ef ; scdef = sdef + c*(d+e+f) ; sbcdef = scdef + b*(c+d+e+f), each nesting
//   the previous; final x = (a'*b')*(c'*d') as a balanced tree.

    initialise_arrays("vbor");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        const real_t *f_flat = &aa[0][0];
        size_t n = LEN_2D;
        size_t vl;
        for (size_t i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m2(n - i);

            vfloat32m2_t va = __riscv_vle32_v_f32m2(&a[i], vl);
            vfloat32m2_t vb = __riscv_vle32_v_f32m2(&b[i], vl);
            vfloat32m2_t vc = __riscv_vle32_v_f32m2(&c[i], vl);
            vfloat32m2_t vd = __riscv_vle32_v_f32m2(&d[i], vl);
            vfloat32m2_t ve = __riscv_vle32_v_f32m2(&e[i], vl);
            vfloat32m2_t vf = __riscv_vle32_v_f32m2(&f_flat[i], vl);

            vfloat32m2_t vef_s = __riscv_vfadd_vv_f32m2(ve, vf, vl);
            vfloat32m2_t vef = __riscv_vfmul_vv_f32m2(ve, vf, vl);
            vfloat32m2_t vsdef = __riscv_vfmacc_vv_f32m2(vef, vd, vef_s, vl);
            vfloat32m2_t vdef_s = __riscv_vfadd_vv_f32m2(vd, vef_s, vl);
            vfloat32m2_t vcdef_s = __riscv_vfadd_vv_f32m2(vc, vdef_s, vl);
            vfloat32m2_t vscdef = __riscv_vfmacc_vv_f32m2(vsdef, vc, vdef_s, vl);
            vfloat32m2_t vsbcdef = __riscv_vfmacc_vv_f32m2(vscdef, vb, vcdef_s, vl);

            vfloat32m2_t va_new = __riscv_vfmul_vv_f32m2(va, vsbcdef, vl);
            vfloat32m2_t vb_new = __riscv_vfmul_vv_f32m2(vb, vscdef, vl);
            vfloat32m2_t vc_new = __riscv_vfmul_vv_f32m2(vc, vsdef, vl);
            vfloat32m2_t vd_new = __riscv_vfmul_vv_f32m2(vd, vef, vl);

            vfloat32m2_t vab = __riscv_vfmul_vv_f32m2(va_new, vb_new, vl);
            vfloat32m2_t vcd = __riscv_vfmul_vv_f32m2(vc_new, vd_new, vl);
            vfloat32m2_t vx = __riscv_vfmul_vv_f32m2(vab, vcd, vl);
            __riscv_vse32_v_f32m2(&x[i], vx, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    real_t a1, b1, c1, d1, e1, f1;
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            a1 = a[i];
            b1 = b[i];
            c1 = c[i];
            d1 = d[i];
            e1 = e[i];
            f1 = aa[0][i];
            a1 = a1 * b1 * c1 + a1 * b1 * d1 + a1 * b1 * e1 + a1 * b1 * f1 +
                a1 * c1 * d1 + a1 * c1 * e1 + a1 * c1 * f1 + a1 * d1 * e1
                + a1 * d1 * f1 + a1 * e1 * f1;
            b1 = b1 * c1 * d1 + b1 * c1 * e1 + b1 * c1 * f1 + b1 * d1 * e1 +
                b1 * d1 * f1 + b1 * e1 * f1;
            c1 = c1 * d1 * e1 + c1 * d1 * f1 + c1 * e1 * f1;
            d1 = d1 * e1 * f1;
            x[i] = a1 * b1 * c1 * d1;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("vbor");
}
