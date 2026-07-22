#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stddef.h>
#include "common.h"
#include "array_defs.h"

#ifdef __riscv_vector
#include <riscv_vector.h>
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
        int i = 0;
        int n = LEN_1D;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t va = __riscv_vfadd_vf_f32m8(vb, 1.0f, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
            i += vl;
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
        size_t avl = LEN_1D / 2;
        real_t *ptr_a_even = &a[0];
        real_t *ptr_a_odd = &a[1];
        real_t *ptr_b_odd = &b[1];
        const ptrdiff_t stride = (ptrdiff_t)(2 * sizeof(real_t));
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va_even = __riscv_vlse32_v_f32m8(ptr_a_even, stride, vl);
            vfloat32m8_t vb_odd = __riscv_vlse32_v_f32m8(ptr_b_odd, stride, vl);
            vfloat32m8_t va_odd = __riscv_vfadd_vv_f32m8(va_even, vb_odd, vl);
            __riscv_vsse32_v_f32m8(ptr_a_odd, stride, va_odd, vl);

            ptr_a_even += 2 * vl;
            ptr_a_odd += 2 * vl;
            ptr_b_odd += 2 * vl;
            avl -= vl;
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
        size_t avl = LEN_1D/2;
        real_t* ptr_a_even = a;
        real_t* ptr_b = b;
        real_t* ptr_c = c;
        real_t* ptr_d = d;
        const ptrdiff_t stride_a = (ptrdiff_t)(2*sizeof(real_t));
        while(avl > 0)
        {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(ptr_d, vl);

            vfloat32m8_t va = __riscv_vfmul_vv_f32m8(vc, vb, vl);
            va = __riscv_vfmacc_vv_f32m8(va, vd, vb, vl);
            va = __riscv_vfmacc_vv_f32m8(va, vc, vc, vl);
            va = __riscv_vfmacc_vv_f32m8(va, vd, vb, vl);
            va = __riscv_vfmacc_vv_f32m8(va, vd, vc, vl);
            
            __riscv_vsse32_v_f32m8(ptr_a_even, stride_a, va, vl);
            ptr_a_even += vl*2;
            ptr_b += vl;
            ptr_c += vl;
            ptr_d += vl;
            avl -= vl;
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
        size_t avl = LEN_1D - 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            size_t base = avl - vl;

            vfloat32m8_t va_old = __riscv_vle32_v_f32m8(&a[base], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);
            vfloat32m8_t va_new = __riscv_vfadd_vv_f32m8(va_old, vb, vl);
            __riscv_vse32_v_f32m8(&a[base + 1], va_new, vl);

            avl -= vl;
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
        size_t avl = LEN_1D;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[LEN_1D - avl], vl);
            vfloat32m8_t va = __riscv_vfadd_vf_f32m8(vb, 1.0f, vl);
            __riscv_vse32_v_f32m8(&a[LEN_1D - avl], va, vl);
            avl -= vl;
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
        size_t avl = LEN_1D - 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[LEN_1D - avl], vl);
            vfloat32m8_t va = __riscv_vfadd_vf_f32m8(vb, a[0], vl);
            __riscv_vse32_v_f32m8(&a[LEN_1D - avl], va, vl);
            avl -= vl;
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
        size_t mid_point = LEN_1D/2;

        float val = a[LEN_1D/2];
        size_t avl = mid_point + 1;
        float *ptr_a = a;
        float *ptr_b = b;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t va = __riscv_vfadd_vf_f32m8(vb, val, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            avl -= vl;
        }

        val = a[mid_point];
        avl = LEN_1D - (mid_point + 1);
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t va = __riscv_vfadd_vf_f32m8(vb, val, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: + scalar replacement -- capture a[N/2] in a per-half invariant scalar */
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        real_t amid = a[LEN_1D/2];
        for (int i = 0; i <= LEN_1D/2; i++)       a[i] = amid + b[i];
        amid = a[LEN_1D/2];
        for (int i = LEN_1D/2+1; i < LEN_1D; i++)  a[i] = amid + b[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: index-set split -- at the single-point dep i=N/2 */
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
            size_t avl = (size_t)i;
            real_t *ptr_aa_row = &aa[i][0];
            real_t *ptr_aa_col = &aa[0][i];
            real_t *ptr_bb_row = &bb[i][0];
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t va_col = __riscv_vlse32_v_f32m8(ptr_aa_col, col_stride, vl);
                vfloat32m8_t vb_row = __riscv_vle32_v_f32m8(ptr_bb_row, vl);
                vfloat32m8_t vout = __riscv_vfadd_vv_f32m8(va_col, vb_row, vl);
                __riscv_vse32_v_f32m8(ptr_aa_row, vout, vl);

                ptr_aa_col += vl * LEN_2D;
                ptr_bb_row += vl;
                ptr_aa_row += vl;
                avl -= vl;
            }
        }
        
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: node-split (array copy-out) -- copy the transpose read aa[j][i] out per row; breaks the aa[i][j] vs aa[j][i] disambiguation wall (the obstacle is analysis, not order) */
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
            size_t avl = LEN_2D - (j + 1);
            real_t *ptr_a = &a[j + 1];
            real_t *ptr_aa = &aa[j][j + 1];
            real_t scalar_neg_a_j = -a[j];
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
                vfloat32m8_t vaa = __riscv_vle32_v_f32m8(ptr_aa, vl);
                va = __riscv_vfmacc_vf_f32m8(va, scalar_neg_a_j, vaa, vl);
                __riscv_vse32_v_f32m8(ptr_a, va, vl);

                ptr_a += vl;
                ptr_aa += vl;
                avl -= vl;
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
        for (int i = 0; i < LEN_2D; i++) {
            size_t avl = LEN_2D;
            real_t* ptr_aa = &aa[i][0];
            real_t* ptr_cc = &cc[0][i];
            real_t* ptr_bb = &bb[i][0];
            const ptrdiff_t stride_cc = (ptrdiff_t)(LEN_2D * sizeof(real_t));
            while (avl > 0)
            {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t vaa = __riscv_vle32_v_f32m8(ptr_aa, vl);
                vfloat32m8_t vbb = __riscv_vle32_v_f32m8(ptr_bb, vl);
                vfloat32m8_t vcc = __riscv_vlse32_v_f32m8(ptr_cc, stride_cc, vl);
                vaa = __riscv_vfmacc_vv_f32m8(vbb, vcc, vaa, vl);
                __riscv_vse32_v_f32m8(ptr_aa, vaa, vl);

                ptr_aa += vl;
                ptr_bb += vl;
                ptr_cc += vl * LEN_2D;
                avl -= vl;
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
        size_t avl = ((LEN_1D - 5 + 4) / 5) * 5;
        real_t* ptr_a = a;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t va_shift1 = __riscv_vle32_v_f32m8(ptr_a + 1, vl);
            va = __riscv_vfmul_vv_f32m8(va_shift1, va, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);
            ptr_a += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: rerolled */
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
        for (int i = 1; i < LEN_2D; i++) {
            size_t avl = (size_t)i;
            real_t *ptr_a_reversed = &a[i-1];
            real_t *ptr_bb_col = &bb[0][i];
            const ptrdiff_t stride_a_reversed = -(ptrdiff_t)sizeof(real_t);
            const ptrdiff_t stride_bb_col = (ptrdiff_t)(LEN_2D*sizeof(real_t));
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(a[i], 1);
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t vbb_col = __riscv_vlse32_v_f32m8(ptr_bb_col, stride_bb_col, vl);
                vfloat32m8_t va_reversed = __riscv_vlse32_v_f32m8(ptr_a_reversed, stride_a_reversed, vl);
                
                vfloat32m8_t vprod = __riscv_vfmul_vv_f32m8(vbb_col, va_reversed, vl);
                vacc = __riscv_vfredusum_vs_f32m8_f32m1(vprod, vacc, vl);
                
                ptr_a_reversed -= vl;
                ptr_bb_col += vl * LEN_2D;
                avl -= vl;
            }
            a[i] = __riscv_vfmv_f_s_f32m1_f32(vacc);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: loop reversal (inner j) -- reassociate the reduction; run m=i-j-1 ascending so the a-read is forward unit-stride, the reversal moves to the bb column */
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
            size_t avl = (size_t)(LEN_2D - 1);
            real_t *ptr_aa_prev_row = &aa[i-1][0];
            real_t *ptr_bb_row = &bb[i][1];
            real_t *ptr_aa_curr_row = &aa[i][1];
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t va_prev_row = __riscv_vle32_v_f32m8(ptr_aa_prev_row, vl);
                vfloat32m8_t vbb_row = __riscv_vle32_v_f32m8(ptr_bb_row, vl);
                vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(va_prev_row, vbb_row, vl);
                __riscv_vse32_v_f32m8(ptr_aa_curr_row, vres, vl);

                ptr_aa_prev_row += vl;
                ptr_bb_row += vl;
                ptr_aa_curr_row += vl;
                avl -= vl;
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
            size_t avl = LEN_2D;
            real_t* ptr_aa_row = &aa[i][0];
            real_t* ptr_aa_prev_row = &aa[i-1][0];
            real_t* ptr_bb_row = &bb[i][0];
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t va_prev_row = __riscv_vle32_v_f32m8(ptr_aa_prev_row, vl);
                vfloat32m8_t vbb_row = __riscv_vle32_v_f32m8(ptr_bb_row, vl);
                vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(va_prev_row, vbb_row, vl);
                __riscv_vse32_v_f32m8(ptr_aa_row, vres, vl);

                ptr_aa_row += vl;
                ptr_aa_prev_row += vl;
                ptr_bb_row += vl;
                avl -= vl;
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
        float *ptr_a = a;
        float *ptr_b = b;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            vfloat32m8_t avec = __riscv_vle32_v_f32m8(ptr_a + 1, vl);
            vfloat32m8_t bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t res = __riscv_vfadd_vv_f32m8(avec, bvec, vl);
            __riscv_vse32_v_f32m8(ptr_a, res, vl);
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

    initialise_arrays("s122");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    struct{int a;int b;} * x = func_args->arg_info;
    int n1 = x->a;
    int n3 = x->b;

    // [TSVC RVV] oracle matches the tested challenge: the GENERAL variable-stride vectorization
    //   (strided vlse/vsse of a with runtime stride n3, reverse load of b). We deliberately do
    //   NOT special-case n3==1 -- a unit-stride specialization would sidestep the variable-stride
    //   / induction-recognition capability this kernel exists to exercise.
    ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(real_t);
    ptrdiff_t a_stride   = (ptrdiff_t)n3 * sizeof(real_t);
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl    = (LEN_1D - (n1 - 1) + n3 - 1) / n3;
        real_t *ptr_a = &a[n1 - 1];
        real_t *ptr_b = &b[LEN_1D - 1];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t va = __riscv_vlse32_v_f32m8(ptr_a, a_stride, vl);
            vfloat32m8_t vb = __riscv_vlse32_v_f32m8(ptr_b, neg_stride, vl);
            va = __riscv_vfadd_vv_f32m8(va, vb, vl);
            __riscv_vsse32_v_f32m8(ptr_a, a_stride, va, vl);

            ptr_a += vl * n3;
            ptr_b -= vl;
            avl -= vl;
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
        size_t avl    = LEN_1D / 2;
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];
        real_t *ptr_d = &d[0];
        real_t *ptr_e = &e[0];
        uint32_t j_base = 0;

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m4(avl);

            vfloat32m4_t vb = __riscv_vle32_v_f32m4(ptr_b, vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(ptr_c, vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(ptr_d, vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(ptr_e, vl);

            vfloat32m4_t vt = __riscv_vfmul_vv_f32m4(vd, ve, vl);
            vfloat32m4_t vbval = __riscv_vfadd_vv_f32m4(vb, vt, vl);
            vfloat32m4_t vcval = __riscv_vfadd_vv_f32m4(vc, vt, vl);

            vbool8_t mask = __riscv_vmfgt_vf_f32m4_b8(vc, 0.f, vl);

            vuint32m4_t vio = __riscv_viota_m_u32m4(mask, vl);
            vuint32m4_t vid = __riscv_vid_v_u32m4(vl);

            vuint32m4_t vidx = __riscv_vadd_vv_u32m4(vid, vio, vl);
            vidx = __riscv_vadd_vx_u32m4(vidx, j_base, vl);
            vuint32m4_t vidx_bytes = __riscv_vsll_vx_u32m4(vidx, 2, vl);

            __riscv_vsoxei32_v_f32m4(a, vidx_bytes, vbval, vl);

            vuint32m4_t vidx_c_bytes = __riscv_vadd_vx_u32m4(vidx_bytes, 4, vl);

            __riscv_vsoxei32_v_f32m4_m(mask, a, vidx_c_bytes, vcval, vl);

            unsigned long extra = __riscv_vcpop_m_b8(mask, vl);
            j_base += vl + extra;

            ptr_b += vl; ptr_c += vl; ptr_d += vl; ptr_e += vl;
            avl -= vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];
        real_t *ptr_d = &d[0];
        real_t *ptr_e = &e[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m4(avl);

            vfloat32m4_t vb = __riscv_vle32_v_f32m4(ptr_b, vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(ptr_c, vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(ptr_d, vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(ptr_e, vl);

            vbool8_t mask = __riscv_vmfgt_vf_f32m4_b8(vb, 0.f, vl);
            vfloat32m4_t vsel = __riscv_vmerge_vvm_f32m4(vc, vb, mask, vl);

            vfloat32m4_t va = __riscv_vfmacc_vv_f32m4(vsel, vd, ve, vl);
            __riscv_vse32_v_f32m4(ptr_a, va, vl);

            ptr_a += vl; ptr_b += vl; ptr_c += vl;
            ptr_d += vl; ptr_e += vl;
            avl -= vl;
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
        size_t avl       = LEN_2D * LEN_2D;
        real_t *ptr_flat = &flat_2d_array[0];
        real_t *ptr_aa   = &aa[0][0];
        real_t *ptr_bb   = &bb[0][0];
        real_t *ptr_cc   = &cc[0][0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t vaa = __riscv_vle32_v_f32m8(ptr_aa, vl);
            vfloat32m8_t vbb = __riscv_vle32_v_f32m8(ptr_bb, vl);
            vfloat32m8_t vcc = __riscv_vle32_v_f32m8(ptr_cc, vl);

            vfloat32m8_t vres = __riscv_vfmacc_vv_f32m8(vaa, vbb, vcc, vl);
            __riscv_vse32_v_f32m8(ptr_flat, vres, vl);

            ptr_flat += vl; ptr_aa += vl; ptr_bb += vl; ptr_cc += vl;
            avl -= vl;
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
    ptrdiff_t flat_stride = LEN_2D * sizeof(real_t);
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            size_t avl = LEN_2D;
            real_t *ptr_bb_prev = &bb[j-1][0];
            real_t *ptr_bb_cur  = &bb[j][0];
            real_t *ptr_cc      = &cc[j][0];
            real_t *ptr_flat    = &flat_2d_array[j-1];

            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);

                vfloat32m8_t vbb_prev = __riscv_vle32_v_f32m8(ptr_bb_prev, vl);
                vfloat32m8_t vcc      = __riscv_vle32_v_f32m8(ptr_cc, vl);
                vfloat32m8_t vflat    = __riscv_vlse32_v_f32m8(ptr_flat, flat_stride, vl);

                vfloat32m8_t vbb_cur = __riscv_vfmacc_vv_f32m8(vbb_prev, vflat, vcc, vl);
                __riscv_vse32_v_f32m8(ptr_bb_cur, vbb_cur, vl);

                ptr_bb_prev += vl;
                ptr_bb_cur  += vl;
                ptr_cc      += vl;
                ptr_flat    += vl * LEN_2D;
                avl -= vl;
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: + interchange */
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++)
            for (int i = 0; i < LEN_2D; i++)
                bb[j][i] = bb[j-1][i] + flat_2d_array[i*LEN_2D + j-1] * cc[j][i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: induction substitution */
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
    ptrdiff_t stride = 2 * sizeof(real_t);
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t avl    = LEN_1D / 2;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];
        real_t *ptr_d = &d[0];
        real_t *ptr_e = &e[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(ptr_d, vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(ptr_e, vl);

            vfloat32m8_t va0 = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);
            __riscv_vsse32_v_f32m8(ptr_a, stride, va0, vl);

            vfloat32m8_t va1 = __riscv_vfmacc_vv_f32m8(vb, vd, ve, vl);
            __riscv_vsse32_v_f32m8(ptr_a + 1, stride, va1, vl);

            ptr_a += vl * 2;
            ptr_b += vl; ptr_c += vl; ptr_d += vl; ptr_e += vl;
            avl -= vl;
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
    ptrdiff_t stride = 2 * sizeof(real_t);
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t avl    = LEN_1D / 2;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];
        real_t *ptr_d = &d[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t vb = __riscv_vlse32_v_f32m8(ptr_b, stride, vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(ptr_d, vl);
            vfloat32m8_t va = __riscv_vfsub_vv_f32m8(vb, vd, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            vfloat32m8_t vc = __riscv_vlse32_v_f32m8(ptr_c, stride, vl);
            vfloat32m8_t vb_new = __riscv_vfadd_vv_f32m8(va, vc, vl);
            __riscv_vsse32_v_f32m8(ptr_b, stride, vb_new, vl);

            ptr_a += vl;
            ptr_b += vl * 2;
            ptr_c += vl * 2;
            ptr_d += vl;
            avl   -= vl;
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
        size_t avl = LEN_1D - 1;
        real_t *ptr_a = &a[0];
        real_t *ptr_a1 = &a[1];
        real_t *ptr_b = &b[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t va1 = __riscv_vle32_v_f32m8(ptr_a1, vl);
            vfloat32m8_t vb  = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t va  = __riscv_vfadd_vv_f32m8(va1, vb, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl; ptr_a1 += vl; ptr_b += vl;
            avl -= vl;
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
        size_t avl = LEN_2D - 1;
        real_t *ptr_dst = &aa[j][1];
        real_t *ptr_src = &aa[k][0];
        real_t *ptr_b   = &b[1];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t vsrc = __riscv_vle32_v_f32m8(ptr_src, vl);
            vfloat32m8_t vb   = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t vres = __riscv_vfmacc_vf_f32m8(vsrc, c1, vb, vl);
            __riscv_vse32_v_f32m8(ptr_dst, vres, vl);

            ptr_dst += vl; ptr_src += vl; ptr_b += vl;
            avl -= vl;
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

    initialise_arrays("s141");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    // [TSVC RVV] oracle uses the interchange -> UNIT-STRIDE row walk: for a fixed packed row j the
    //   elements flat_2d_array[base .. base+j] and bb[j][0..j] are BOTH contiguous, so no gather is
    //   needed. This beats a gather/scatter over the nonlinear column index (measured 42k vs 57k) and
    //   is the same vectorization the stage-1 source reaches.
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int j = 0; j < LEN_2D; j++) {
            int base = j * (j + 1) / 2;
            size_t avl = (size_t)(j + 1);
            real_t *ptr_flat = &flat_2d_array[base];
            real_t *ptr_bb   = &bb[j][0];
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t vflat = __riscv_vle32_v_f32m8(ptr_flat, vl);
                vfloat32m8_t vbb   = __riscv_vle32_v_f32m8(ptr_bb, vl);
                vflat = __riscv_vfadd_vv_f32m8(vflat, vbb, vl);
                __riscv_vse32_v_f32m8(ptr_flat, vflat, vl);
                ptr_flat += vl; ptr_bb += vl; avl -= vl;
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: interchanged */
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
        size_t avl = LEN_1D - 1;
        real_t *ptr_a = &a[0];
        real_t *ptr_a1 = &a[1];
        real_t *ptr_b = &b[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t va1 = __riscv_vle32_v_f32m8(ptr_a1, vl);
            vfloat32m8_t vb  = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t va  = __riscv_vfadd_vv_f32m8(va1, vb, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl; ptr_a1 += vl; ptr_b += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: inlined */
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
        size_t avl = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];
        real_t *ptr_d = &d[0];
        real_t *ptr_e = &e[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t vd = __riscv_vle32_v_f32m8(ptr_d, vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(ptr_e, vl);
            vfloat32m8_t vb = __riscv_vfmul_vv_f32m8(vd, ve, vl);
            __riscv_vse32_v_f32m8(ptr_b, vb, vl);

            vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            va = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl; ptr_b += vl; ptr_c += vl;
            ptr_d += vl; ptr_e += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: inlined */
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m8_t avec, bvec, cvec, dvec, evec, temp;
        vbool4_t mask1, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            mask1 = __riscv_vmflt_vf_f32m8_b4(bvec, 0, vl);
            mask2 = __riscv_vmnot_m_b4(mask1, vl);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            evec = __riscv_vle32_v_f32m8(ptr_e, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, dvec, dvec, vl);
            __riscv_vse32_v_f32m8_m(mask1, ptr_c + 1, temp, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            temp = __riscv_vfmacc_vv_f32m8(cvec, dvec, evec, vl);
            __riscv_vse32_v_f32m8_m(mask2, ptr_a, temp, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: + distribute -- split into c-producer then c-consumer, which BREAKS the carried c[i+1]->c[i] dep so clang vectorizes each masked loop */
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 0; i < LEN_1D-1; ++i) if (b[i] <  (real_t)0.) c[i+1] = a[i] + d[i] * d[i];
        for (int i = 0; i < LEN_1D-1; ++i) if (b[i] >= (real_t)0.) a[i]   = c[i] + d[i] * e[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: goto->if normalization (non-enabling) -- control-flow NORMALIZATION, not an alphabet transform; clang stays SCALAR here (the carried c[i+1]->c[i] dep blocks a single masked loop unless the compiler does the store-then-reload the intrinsic uses) */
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m8_t avec, bvec, cvec, dvec, evec, temp;
        vbool4_t mask1, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            mask1 = __riscv_vmflt_vf_f32m8_b4(cvec, 0, vl);
            mask2 = __riscv_vmnot_m_b4(mask1, vl);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            evec = __riscv_vle32_v_f32m8(ptr_e, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, dvec, dvec, vl);
            __riscv_vse32_v_f32m8_m(mask1, ptr_b, temp, vl);
            temp = __riscv_vfmacc_vv_f32m8(cvec, dvec, evec, vl);
            __riscv_vse32_v_f32m8_m(mask2, ptr_a, temp, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: + distribute -- split the mutually-exclusive regions; the alphabet transform clang needs (it then masks each loop) */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; ++i) if (c[i] >= (real_t)0.) a[i] = c[i] + d[i] * e[i];
        for (int i = 0; i < LEN_1D-1; ++i) if (c[i] <  (real_t)0.) b[i] = a[i] + d[i] * d[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: goto->if normalization (non-enabling) -- control-flow NORMALIZATION, not an alphabet transform; clang/gcc do it free (a masking-capable compiler vectorizes here, clang does not) */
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
            float *ptr_a = a;
            float *ptr_b = b;
            float *ptr_c = c;
            vfloat32m8_t avec, bvec, cvec, temp;
            for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl) {
                vl = __riscv_vsetvl_e32m8(n);
                avec = __riscv_vle32_v_f32m8(ptr_a + k, vl);
                bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
                cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
                temp = __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);
                __riscv_vse32_v_f32m8(ptr_a, temp, vl);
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

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        int i = 0;
        while (i < LEN_1D) {
            size_t vl = __riscv_vsetvl_e32m8(LEN_1D - i);

            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t va = __riscv_vlse32_v_f32m8(&a[i * inc], inc * sizeof(real_t), vl);

            va = __riscv_vfadd_vv_f32m8(va, vb, vl);

            __riscv_vsse32_v_f32m8(&a[i * inc], inc * sizeof(real_t), va, vl);

            i += vl;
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

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        int i = n1 - 1;

        while (i < LEN_1D) {
            size_t vl = __riscv_vsetvl_e32m8((LEN_1D - i + n3 - 1) / n3);

            vfloat32m8_t va = __riscv_vlse32_v_f32m8(&a[i], n3 * sizeof(real_t), vl);
            vfloat32m8_t vb = __riscv_vlse32_v_f32m8(&b[i], n3 * sizeof(real_t), vl);

            va = __riscv_vfadd_vv_f32m8(va, vb, vl);

            __riscv_vsse32_v_f32m8(&a[i], n3 * sizeof(real_t), va, vl);

            i += n3 * vl;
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
        int i = 0;
        while(i < LEN_1D/2) {
            size_t vl = __riscv_vsetvl_e32m8(LEN_1D/2 - i);

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);

            va = __riscv_vfadd_vv_f32m8(va, vb, vl);

            __riscv_vse32_v_f32m8(&a[i + k] , va, vl);

            i += vl;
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
        int i = 0;
        while (i < M) {
            size_t vl = __riscv_vsetvl_e32m8(M - i);

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);

            va = __riscv_vfadd_vv_f32m8(va, vb, vl);

            __riscv_vse32_v_f32m8(&a[i + M], va, vl);

            i += vl;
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

    ptrdiff_t stride = (ptrdiff_t)(inc * sizeof(real_t));

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl    = (size_t)((LEN_1D - 2) / inc + 1);
        real_t *ptr_dst = &a[0];
        real_t *ptr_src = &a[inc];
        real_t *ptr_b   = &b[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va_src = __riscv_vlse32_v_f32m8(ptr_src, stride, vl);
            vfloat32m8_t vb     = __riscv_vlse32_v_f32m8(ptr_b,   stride, vl);
            vfloat32m8_t vres   = __riscv_vfadd_vv_f32m8(va_src, vb, vl);
            __riscv_vsse32_v_f32m8(ptr_dst, stride, vres, vl);

            ptr_dst += vl * inc;
            ptr_src += vl * inc;
            ptr_b   += vl * inc;
            avl     -= vl;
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
            real_t cj     = c[j];
            size_t avl    = (size_t)m;
            real_t *ptr_a = &a[0];
            real_t *ptr_b = &b[m - j - 1];

            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
                vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
                va = __riscv_vfmacc_vf_f32m8(va, cj, vb, vl);
                __riscv_vse32_v_f32m8(ptr_a, va, vl);

                ptr_a += vl;
                ptr_b += vl;
                avl   -= vl;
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
        size_t avl = LEN_1D - 2;
        real_t *ptr_a  = &a[1];
        real_t *ptr_bm = &b[0];
        real_t *ptr_bp = &b[2];
        real_t *ptr_b  = &b[1];
        real_t *ptr_c  = &c[1];
        real_t *ptr_d  = &d[1];
        real_t *ptr_e  = &e[1];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t vbp = __riscv_vle32_v_f32m8(ptr_bp, vl);
            vfloat32m8_t vd  = __riscv_vle32_v_f32m8(ptr_d, vl);
            vfloat32m8_t ve  = __riscv_vle32_v_f32m8(ptr_e, vl);
            vfloat32m8_t vb  = __riscv_vfnmsac_vv_f32m8(vbp, ve, vd, vl);
            __riscv_vse32_v_f32m8(ptr_b, vb, vl);

            vfloat32m8_t vbm = __riscv_vle32_v_f32m8(ptr_bm, vl);
            vfloat32m8_t vc  = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t va  = __riscv_vfmacc_vv_f32m8(vbm, vc, vd, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl; ptr_bm += vl; ptr_bp += vl;
            ptr_b += vl; ptr_c += vl; ptr_d += vl; ptr_e += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: reordered */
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
        size_t avl = LEN_1D - 1;
        real_t *ptr_a  = &a[0];
        real_t *ptr_a1 = &a[1];
        real_t *ptr_b  = &b[0];
        real_t *ptr_c  = &c[0];
        real_t *ptr_d  = &d[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t va1 = __riscv_vle32_v_f32m8(ptr_a1, vl);
            vfloat32m8_t vd  = __riscv_vle32_v_f32m8(ptr_d, vl);
            vfloat32m8_t vb  = __riscv_vle32_v_f32m8(ptr_b, vl);
            vb = __riscv_vfmacc_vv_f32m8(vb, va1, vd, vl);
            __riscv_vse32_v_f32m8(ptr_b, vb, vl);

            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);
            va = __riscv_vfmul_vv_f32m8(va, vc, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl; ptr_a1 += vl; ptr_b += vl;
            ptr_c += vl; ptr_d += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: reordered */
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
        size_t avl = LEN_1D - 2;
        real_t *ptr_a   = &a[1];
        real_t *ptr_a1  = &a[2];
        real_t *ptr_bm  = &b[0];
        real_t *ptr_b   = &b[1];
        real_t *ptr_c   = &c[1];
        real_t *ptr_d   = &d[1];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t va1 = __riscv_vle32_v_f32m8(ptr_a1, vl);
            vfloat32m8_t vd  = __riscv_vle32_v_f32m8(ptr_d, vl);
            vfloat32m8_t vb  = __riscv_vfmul_vv_f32m8(va1, vd, vl);
            __riscv_vse32_v_f32m8(ptr_b, vb, vl);

            vfloat32m8_t vbm = __riscv_vle32_v_f32m8(ptr_bm, vl);
            vfloat32m8_t vc  = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t va  = __riscv_vfadd_vv_f32m8(vbm, vc, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl; ptr_a1 += vl; ptr_bm += vl;
            ptr_b += vl; ptr_c += vl; ptr_d += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: reordered */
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
        float *ptr_a = a + 1;
        float *ptr_c = c + 1;
        float *ptr_d = d + 1;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_c += vl, ptr_d += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            vfloat32m8_t avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            vfloat32m8_t res =  __riscv_vfmacc_vv_f32m8(avec, cvec, dvec, vl);
            __riscv_vse32_v_f32m8(ptr_a, res, vl);
        }
        for (int i = 1; i < LEN_1D; i++) {
            b[i] = b[i - 1] + a[i] + d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: distributed */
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

    initialise_arrays("s1221");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        /* distance == VL == 4: b[i-4] for a group IS the previous group's result -> carry in a
           register, no reload. VL==4 for VLEN>=128; vsetvl hoisted, literal +4 advance. */
        size_t vl = __riscv_vsetvl_e32m1(4);
        float *ptr_a = a + 4;
        float *ptr_b = b + 4;
        float *b_end = b + LEN_1D;
        vfloat32m1_t prev = __riscv_vle32_v_f32m1(b, vl);   /* b[0..3], the first b[i-4] group */
        for (; ptr_b + 4 <= b_end; ptr_a += 4, ptr_b += 4) {
            vfloat32m1_t avec = __riscv_vle32_v_f32m1(ptr_a, vl);
            prev = __riscv_vfadd_vv_f32m1(prev, avec, vl);
            __riscv_vse32_v_f32m1(ptr_b, prev, vl);
        }
        for (; ptr_b < b_end; ptr_a++, ptr_b++) *ptr_b = *(ptr_b - 4) + *ptr_a;  /* tail < 4 */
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
    for (int nl = 0; nl < BENCH_ITERS(iterations, 2); nl++) {
        {
            size_t avl = LEN_1D - 1;
            real_t *ptr_a = &a[1], *ptr_b = &b[1], *ptr_c = &c[1];
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
                vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
                vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);
                va = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
                __riscv_vse32_v_f32m8(ptr_a, va, vl);
                ptr_a += vl; ptr_b += vl; ptr_c += vl; avl -= vl;
            }
        }
        for (int i = 1; i < LEN_1D; i++) b[i] = b[i - 1] * b[i - 1] * a[i];
        {
            size_t avl = LEN_1D - 1;
            real_t *ptr_a = &a[1], *ptr_b = &b[1], *ptr_c = &c[1];
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
                vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
                vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);
                va = __riscv_vfnmsac_vv_f32m8(va, vb, vc, vl);
                __riscv_vse32_v_f32m8(ptr_a, va, vl);
                ptr_a += vl; ptr_b += vl; ptr_c += vl; avl -= vl;
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: distributed */
    for (int nl = 0; nl < BENCH_ITERS(iterations, 2); nl++) {
        for (int i = 1; i < LEN_1D; i++) a[i] += b[i] * c[i];
        for (int i = 1; i < LEN_1D; i++) b[i] = b[i - 1] * b[i - 1] * a[i];
        for (int i = 1; i < LEN_1D; i++) a[i] -= b[i] * c[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(iterations, 2); nl++) {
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
            float *ptr_aa = aa[j - 1];
            float *ptr_bb = bb[j];
            float *ptr_des = aa[j];
            vfloat32m8_t aavec, bbvec, temp;
            size_t n = LEN_2D;
            for (size_t vl; n > 0; n -= vl, ptr_aa += vl, ptr_bb += vl, ptr_des += vl) {
                vl = __riscv_vsetvl_e32m8(n);
                aavec = __riscv_vle32_v_f32m8(ptr_aa, vl);
                bbvec = __riscv_vle32_v_f32m8(ptr_bb, vl);
                temp = __riscv_vfadd_vv_f32m8(aavec, bbvec, vl);
                __riscv_vse32_v_f32m8(ptr_des, temp, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: interchanged */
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

    initialise_arrays("s232");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    // [TSVC RVV] triangular interchange -> inner j is parallel but STRIDED (stride LEN_2D). Use
    //   native strided vlse/vsse, NOT indexed gather: the access is a constant stride, so a gather
    //   only inflates real hardware cost (element-serialized addressing) while spike's instret hides
    //   it (a gather counts ~1 instr). The earlier vluxei version looked cheaper only from m8 LMUL.
    const ptrdiff_t stride = (ptrdiff_t)LEN_2D * sizeof(float);
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            int j = i;
            int n = LEN_2D - j;

            float *ptr_aa = &aa[j][i - 1];
            float *ptr_bb = &bb[j][i];
            float *ptr_des = &aa[j][i];

            for (size_t vl; n > 0; n -= vl, ptr_aa += vl * LEN_2D, ptr_bb += vl * LEN_2D, ptr_des += vl * LEN_2D) {
                vl = __riscv_vsetvl_e32m8(n);
                vfloat32m8_t aavec = __riscv_vlse32_v_f32m8(ptr_aa, stride, vl);
                vfloat32m8_t bbvec = __riscv_vlse32_v_f32m8(ptr_bb, stride, vl);
                vfloat32m8_t temp  = __riscv_vfmacc_vv_f32m8(bbvec, aavec, aavec, vl);
                __riscv_vsse32_v_f32m8(ptr_des, stride, temp, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: interchanged */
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
            float *ptr_aa = &aa[i][0];
            float *ptr_bb = &bb[i][0];
            float *ptr_cc = &cc[i][0];
            vfloat32m8_t aavec, bbvec, ccvec, temp;
            size_t n = i + 1;
            for (size_t vl; n > 0; n -= vl, ptr_aa += vl, ptr_bb += vl, ptr_cc += vl) {
                vl = __riscv_vsetvl_e32m8(n);
                bbvec = __riscv_vle32_v_f32m8(ptr_bb, vl);
                ccvec = __riscv_vle32_v_f32m8(ptr_cc, vl);
                temp = __riscv_vfadd_vv_f32m8(bbvec, ccvec, vl);
                __riscv_vse32_v_f32m8(ptr_aa, temp, vl);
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
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            float *ptr_aa_curr = &aa[j][1];
            float *ptr_aa_prev = &aa[j-1][1];
            float *ptr_cc = &cc[j][1];
            size_t n = LEN_2D - 1;
            for (size_t vl; n > 0; n -= vl, ptr_aa_curr += vl, ptr_aa_prev += vl, ptr_cc += vl) {
                vl = __riscv_vsetvl_e32m8(n);
                vfloat32m8_t aavec = __riscv_vle32_v_f32m8(ptr_aa_prev, vl);
                vfloat32m8_t ccvec   = __riscv_vle32_v_f32m8(ptr_cc, vl);
                vfloat32m8_t res  = __riscv_vfadd_vv_f32m8(aavec, ccvec, vl);
                __riscv_vse32_v_f32m8(ptr_aa_curr, res, vl);
            }
        }
        for (int i = 1; i < LEN_2D; i++) {
            float *ptr_bb_curr = &bb[1][i];
            float *ptr_bb_prev = &bb[1][i-1];
            float *ptr_cc = &cc[1][i];
            size_t stride = LEN_2D * sizeof(float);
            size_t n = LEN_2D - 1;
            for (size_t vl; n > 0; n -= vl, ptr_bb_curr += vl * LEN_2D, ptr_bb_prev += vl * LEN_2D, ptr_cc += vl * LEN_2D) {
                vl = __riscv_vsetvl_e32m8(n);
                vfloat32m8_t bbvec = __riscv_vlse32_v_f32m8(ptr_bb_prev, stride, vl);
                vfloat32m8_t ccvec  = __riscv_vlse32_v_f32m8(ptr_cc, stride, vl);
                vfloat32m8_t res  = __riscv_vfadd_vv_f32m8(bbvec, ccvec, vl);
                __riscv_vsse32_v_f32m8(ptr_bb_curr, stride, res, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: + interchange (aa loop) -- profitability: loop is distance-0, stages improve locality */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++)
            for (int i = 1; i < LEN_2D; i++)
                aa[j][i] = aa[j-1][i] + cc[j][i];
        for (int i = 1; i < LEN_2D; i++)
            for (int j = 1; j < LEN_2D; j++)
                bb[j][i] = bb[j][i-1] + cc[j][i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: distributed */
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
            float *ptr_aa_curr = &aa[j][1];
            float *ptr_aa_prev = &aa[j-1][1];
            float *ptr_cc = &cc[j][1];
            size_t n = LEN_2D - 1;
            for (size_t vl; n > 0; n -= vl, ptr_aa_curr += vl, ptr_aa_prev += vl, ptr_cc += vl) {
                vl = __riscv_vsetvl_e32m8(n);
                vfloat32m8_t v_prev = __riscv_vle32_v_f32m8(ptr_aa_prev, vl);
                vfloat32m8_t v_cc   = __riscv_vle32_v_f32m8(ptr_cc, vl);
                vfloat32m8_t v_res  = __riscv_vfadd_vv_f32m8(v_prev, v_cc, vl);
                __riscv_vse32_v_f32m8(ptr_aa_curr, v_res, vl);
            }
        }

        for (int i = 1; i < LEN_2D; i++) {
            float *ptr_bb_curr = &bb[i][1];
            float *ptr_bb_prev = &bb[i-1][1];
            float *ptr_cc = &cc[i][1];
            size_t n = LEN_2D - 1;
            for (size_t vl; n > 0; n -= vl, ptr_bb_curr += vl, ptr_bb_prev += vl, ptr_cc += vl) {
                vl = __riscv_vsetvl_e32m8(n);
                vfloat32m8_t v_prev = __riscv_vle32_v_f32m8(ptr_bb_prev, vl);
                vfloat32m8_t v_cc   = __riscv_vle32_v_f32m8(ptr_cc, vl);
                vfloat32m8_t v_res  = __riscv_vfadd_vv_f32m8(v_prev, v_cc, vl);
                __riscv_vse32_v_f32m8(ptr_bb_curr, v_res, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: + interchange */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++)
            for (int i = 1; i < LEN_2D; i++)
                aa[j][i] = aa[j-1][i] + cc[j][i];
        for (int i = 1; i < LEN_2D; i++)
            for (int j = 1; j < LEN_2D; j++)
                bb[i][j] = bb[i-1][j] + cc[i][j];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: distributed */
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            vfloat32m8_t avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t res =  __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);
            __riscv_vse32_v_f32m8(ptr_a, res, vl);
        }
        for (int j = 1; j < LEN_2D; j++) {
            float *ptr_aa_curr = &aa[j][0];
            float *ptr_aa_prev = &aa[j-1][0];
            float *ptr_bb = &bb[j][0];
            ptr_a = a;
            size_t n = LEN_2D - 1;
            for (size_t vl; n > 0; n -= vl, ptr_aa_curr += vl, ptr_aa_prev += vl, ptr_bb += vl, ptr_a += vl) {
                vl = __riscv_vsetvl_e32m8(n);
                vfloat32m8_t v_prev = __riscv_vle32_v_f32m8(ptr_aa_prev, vl);
                vfloat32m8_t v_bb   = __riscv_vle32_v_f32m8(ptr_bb, vl);
                vfloat32m8_t v_a    = __riscv_vle32_v_f32m8(ptr_a, vl);
                vfloat32m8_t v_res  = __riscv_vfmacc_vv_f32m8(v_prev, v_bb, v_a, vl);
                __riscv_vse32_v_f32m8(ptr_aa_curr, v_res, vl);
            }
        }
#else  /* staged scalar source */
  #if TRANSFORM_STAGE >= 2  /* stage 2: + interchange (S2 nest, i inner) -- vectorizes the DOMINANT j-i nest (79M->17M). LEGALITY (base's dominant work is scalar), also improves locality (contiguous inner i) */
        for (int i = 0; i < LEN_2D; i++) a[i] += b[i] * c[i];
        for (int j = 1; j < LEN_2D; j++)
            for (int i = 0; i < LEN_2D; i++)
                aa[j][i] = aa[j-1][i] + bb[j][i] * a[i];
  #elif TRANSFORM_STAGE >= 1  /* stage 1: distribute -- split the 1D update out of the imperfect nest, the prerequisite that makes the S2 nest interchangeable */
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
        size_t avl = LEN_1D - 1;
        size_t base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[base], vl);
            vfloat32m8_t va1 = __riscv_vle32_v_f32m8(&a[base+1], vl);
            vfloat32m8_t va = __riscv_vfmul_vv_f32m8(vb, vc, vl);
            va = __riscv_vfmul_vv_f32m8(va, vd, vl);
            __riscv_vse32_v_f32m8(&a[base], va, vl);
            va1 = __riscv_vfmul_vv_f32m8(va, va1, vl);
            vb = __riscv_vfmul_vv_f32m8(va1, vd, vl);
            __riscv_vse32_v_f32m8(&b[base], vb, vl);
            base += vl;
            avl -= vl;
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
        size_t avl = LEN_1D -1;
        real_t *a_ptr = a + 1;
        real_t *b_ptr = b + 1;
        real_t *c_ptr = c + 1;
        real_t *d_ptr = d + 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m4(avl);
            real_t a_prev_scalar = *(a_ptr - 1);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(b_ptr, vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(c_ptr, vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(d_ptr, vl);
            vfloat32m4_t vs1 = __riscv_vfmv_v_f_f32m4(s1, vl);
            vfloat32m4_t vs2 = __riscv_vfmv_v_f_f32m4(s2, vl);

            vfloat32m4_t vtemp = __riscv_vfadd_vv_f32m4(vs1, vs2, vl);
            vtemp = __riscv_vfadd_vv_f32m4(vtemp, vb, vl);
            vtemp = __riscv_vfadd_vv_f32m4(vtemp, vc, vl);
            vtemp = __riscv_vfadd_vv_f32m4(vtemp, vd, vl);

            vfloat32m4_t va = __riscv_vfmv_v_f_f32m4(a_prev_scalar, vl);
            vfloat32m4_t vzero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            for(int shift=1; shift < vl; shift*=2){
                vfloat32m4_t vtemp_shifted = __riscv_vslideup_vx_f32m4(vzero, vtemp, shift, vl);
                vtemp = __riscv_vfadd_vv_f32m4(vtemp, vtemp_shifted, vl);
            }
            va = __riscv_vfadd_vv_f32m4(va, vtemp, vl);

            __riscv_vse32_v_f32m4(a_ptr, va, vl);

            a_ptr += vl;
            b_ptr += vl;
            c_ptr += vl;
            d_ptr += vl;
            avl -= vl;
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
        size_t avl = LEN_1D -1;
        size_t base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m4(avl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[base], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[base], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[base], vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(&e[base], vl);
            vfloat32m4_t va1 = __riscv_vle32_v_f32m4(&a[base+1], vl);

            vfloat32m4_t va = __riscv_vfmacc_vv_f32m4(vb, vc, vd, vl);
            vb = __riscv_vfmacc_vv_f32m4(va, vd, ve, vl);
            va = __riscv_vfmacc_vv_f32m4(vb, va1, vd, vl);
            __riscv_vse32_v_f32m4(&a[base], va, vl);
            __riscv_vse32_v_f32m4(&b[base], vb, vl);

            base += vl;
            avl -= vl;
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
        size_t avl = LEN_1D - 1;
        size_t base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m4(avl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[base], vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[base], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[base], vl);
            vfloat32m4_t va_next = __riscv_vle32_v_f32m4(&a[base + 1], vl);
            vfloat32m4_t va = __riscv_vfmacc_vv_f32m4(vb, vc, vd, vl);
            vfloat32m4_t vb_new = __riscv_vfadd_vv_f32m4(vc, vb, vl);
            vfloat32m4_t va_out = __riscv_vfmacc_vv_f32m4(vb_new, va_next, vd, vl);
            __riscv_vse32_v_f32m4(&a[base + 1], va_out, vl);
            __riscv_vse32_v_f32m4(&b[base], vb_new, vl);
            __riscv_vse32_v_f32m4(&a[base], va, vl);

            base += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: + reorder (WAW) -- write a[i] after a[i+1] so the later store wins the carried WAW */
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
#elif TRANSFORM_STAGE >= 1  /* stage 1: node-split -- preload a[i+1] to break the anti (WAW still present) */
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
        size_t avl = LEN_1D - 1;
        size_t base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);
            vfloat32m8_t va_next = __riscv_vle32_v_f32m8(&a[base + 1], vl);
            
            vfloat32m8_t va = __riscv_vfmacc_vv_f32m8(vb, vc, vc, vl);
            va = __riscv_vfmacc_vv_f32m8(va, vb, vb, vl);
            va = __riscv_vfadd_vv_f32m8(va, vc, vl);
            __riscv_vse32_v_f32m8(&a[base], va, vl);
            vfloat32m8_t vd = __riscv_vfadd_vv_f32m8(va, va_next, vl);
            __riscv_vse32_v_f32m8(&d[base], vd, vl);

            base += vl;
            avl -= vl;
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
        size_t avl = LEN_1D - 1;
        size_t base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[base], vl);
            vfloat32m8_t va_next = __riscv_vfadd_vv_f32m8(vb, ve, vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vc, vl);
            __riscv_vse32_v_f32m8(&a[base + 1], va_next, vl);
            __riscv_vse32_v_f32m8(&a[base], va, vl);

            base += vl;
            avl -= vl;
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
    real_t s;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t avl = LEN_1D;
        real_t *a_ptr = a;
        real_t *b_ptr = b;
        real_t *c_ptr = c;
        real_t *d_ptr = d;
        while (avl > 0)
        {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(b_ptr, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(c_ptr, vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(d_ptr, vl);
            vfloat32m8_t vs = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);
            vs = __riscv_vfmul_vv_f32m8(vs, vs, vl);
            __riscv_vse32_v_f32m8(a_ptr, vs, vl);

            a_ptr += vl;
            b_ptr += vl;
            c_ptr += vl;
            d_ptr += vl;
            avl -= vl;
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
    real_t s;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t avl = LEN_1D;
        real_t *a_ptr = a;
        real_t *b_ptr = b;
        real_t *c_ptr = c;
        real_t *d_ptr = d;
        real_t *e_ptr = e;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m4(avl);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(a_ptr, vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(b_ptr, vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(c_ptr, vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(d_ptr, vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(e_ptr, vl);

            vfloat32m4_t vs = __riscv_vfadd_vv_f32m4(vb, vc, vl);
            vb = __riscv_vfadd_vv_f32m4(va, vd, vl);
            va = __riscv_vfmul_vv_f32m4(vs, ve, vl);

            __riscv_vse32_v_f32m4(a_ptr, va, vl);
            __riscv_vse32_v_f32m4(b_ptr, vb, vl);

            a_ptr += vl;
            b_ptr += vl;
            c_ptr += vl;
            d_ptr += vl;
            e_ptr += vl;
            avl -= vl;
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
        size_t avl = LEN_1D, base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[base], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[base], vl);
            vfloat32m8_t vsc = __riscv_vfadd_vv_f32m8(vb, vc, vl);
            vfloat32m8_t vs  = __riscv_vfslide1up_vf_f32m8(vsc, carry, vl);
            vfloat32m8_t va  = __riscv_vfmul_vv_f32m8(vs, ve, vl);
            vfloat32m8_t vbn = __riscv_vfadd_vv_f32m8(va, vd, vl);
            __riscv_vse32_v_f32m8(&a[base], va, vl);
            __riscv_vse32_v_f32m8(&b[base], vbn, vl);
            carry = __riscv_vfmv_f_s_f32m8_f32(__riscv_vslidedown_vx_f32m8(vsc, vl - 1, vl));
            base += vl; avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: scalar expansion */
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
        size_t avl = LEN_1D - 1, base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[base], vl);
            vfloat32m8_t va1 = __riscv_vfadd_vv_f32m8(vb, vc, vl);
            __riscv_vse32_v_f32m8(&a[base + 1], va1, vl);
            vfloat32m8_t vbn = __riscv_vfmul_vv_f32m8(vc, ve, vl);
            __riscv_vse32_v_f32m8(&b[base], vbn, vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[base], vl);
            vfloat32m8_t vd = __riscv_vfmul_vv_f32m8(va, ve, vl);
            __riscv_vse32_v_f32m8(&d[base], vd, vl);
            base += vl; avl -= vl;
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
    real_t t, s;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        t = (real_t) 0.;
        
        a[0] = b[0] * c[0];
        size_t avl = LEN_1D - 1;
        size_t base = 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);
            vfloat32m8_t vb1 = __riscv_vle32_v_f32m8(&b[base-1], vl);
            vfloat32m8_t vc1 = __riscv_vle32_v_f32m8(&c[base-1], vl);
            vfloat32m8_t vs = __riscv_vfmul_vv_f32m8(vb, vc, vl);
            vfloat32m8_t vt = __riscv_vfmul_vv_f32m8(vb1, vc1, vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vs, vt, vl);
            __riscv_vse32_v_f32m8(&a[base], va, vl);

            base += vl;
            avl -= vl;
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
    real_t s;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl = LEN_1D;
        size_t base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m4(avl);
            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[base], vl);
            vfloat32m4_t vb = __riscv_vle32_v_f32m4(&b[base], vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(&d[base], vl);
            vbool8_t mask = __riscv_vmfgt_vv_f32m4_b8(va, vb, vl);
            vfloat32m4_t vs = __riscv_vfnmsac_vv_f32m4(va, vb, vd, vl);
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(&c[base], vl);
            vc = __riscv_vfadd_vv_f32m4(vc, vs, vl);
            __riscv_vse32_v_f32m4_m(mask, &c[base], vc, vl);
            __riscv_vse32_v_f32m4_m(mask, &a[base], vs, vl);
        
            base += vl;
            avl -= vl;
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
    real_t x;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        a[0] = (b[0] + b[LEN_1D-1]) * (real_t).5;
        size_t avl = LEN_1D - 1;
        size_t base = 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);
            vfloat32m8_t vx = __riscv_vle32_v_f32m8(&b[base-1], vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vx, vl);
            va = __riscv_vfmul_vf_f32m8(va, (real_t).5, vl);
            __riscv_vse32_v_f32m8(&a[base], va, vl);

            base += vl;
            avl -= vl;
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
    real_t x, y;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        a[0] = (b[0] + b[LEN_1D-1] + b[LEN_1D-2]) * (real_t).333;
        a[1] = (b[1] + b[0] + b[LEN_1D-1]) * (real_t).333;
        size_t avl = LEN_1D - 2;
        size_t base = 2;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);
            vfloat32m8_t vx = __riscv_vle32_v_f32m8(&b[base-1], vl);
            vfloat32m8_t vy = __riscv_vle32_v_f32m8(&b[base-2], vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vx, vl);
            va = __riscv_vfadd_vv_f32m8(va, vy, vl);
            va = __riscv_vfmul_vf_f32m8(va, (real_t).333, vl);
            __riscv_vse32_v_f32m8(&a[base], va, vl);

            base += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: peel wraparound -- carry scalars x,y are b[i-1],b[i-2] with wrapped initials; peel i=0,1 then a parallel 3-point stencil */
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
            size_t avl = LEN_2D;
            real_t* ptr_aa = &aa[j][0];
            real_t* ptr_bb = &bb[j][0];
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t vaj = __riscv_vfmv_v_f_f32m8(a[j], vl);
                vfloat32m8_t vbb = __riscv_vle32_v_f32m8(ptr_bb, vl);
                vfloat32m8_t vdj = __riscv_vfmv_v_f_f32m8(d[j], vl);
                vfloat32m8_t vaa = __riscv_vfmacc_vv_f32m8(vaj, vbb, vdj, vl);
                __riscv_vse32_v_f32m8(ptr_aa, vaa, vl);
                ptr_aa += vl;
                ptr_bb += vl;
                avl -= vl;
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: interchanged */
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
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        ptrdiff_t stride = (ptrdiff_t)(sizeof(real_t) * LEN_2D);
        for (int i = 1; i < LEN_2D; i++) {
            size_t avl = LEN_2D;
            size_t base = 0;
            real_t ai_new = aa[LEN_2D-1][i] - a[i-1];
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t va_prev = __riscv_vfmv_v_f_f32m8(a[i-1], vl);
                vfloat32m8_t vbb = __riscv_vlse32_v_f32m8(&bb[base][i], stride, vl);
                vfloat32m8_t vaa = __riscv_vlse32_v_f32m8(&aa[base][i], stride, vl);
                vaa = __riscv_vfsub_vv_f32m8(vaa, va_prev, vl);
                vaa = __riscv_vfadd_vv_f32m8(vaa, vbb, vl);
                __riscv_vsse32_v_f32m8(&aa[base][i], stride, vaa, vl);
                
                base += vl;
                avl -= vl;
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
    real_t s;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        s = 0.;
        size_t avl = LEN_2D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        float *ptr_aa0 = aa[0];
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m4(avl);

            vfloat32m4_t va   = __riscv_vle32_v_f32m4(ptr_a, vl);
            vfloat32m4_t vd   = __riscv_vle32_v_f32m4(ptr_d, vl);
            vfloat32m4_t vc   = __riscv_vle32_v_f32m4(ptr_c, vl);
            vfloat32m4_t vaa0 = __riscv_vle32_v_f32m4(ptr_aa0, vl);

            vbool8_t mask = __riscv_vmfgt_vf_f32m4_b8(va, 0.0f, vl);

            vfloat32m4_t vdd = __riscv_vfmul_vv_f32m4(vd, vd, vl);

            vfloat32m4_t vdd_compressed = __riscv_vcompress_vm_f32m4(vdd, mask, vl);

            vuint32m4_t vidx = __riscv_viota_m_u32m4(mask, vl);

            vuint32m4_t vidx_lastactive  = __riscv_vsub_vx_u32m4(vidx, 1, vl);
            vuint32m4_t vidx_gather = __riscv_vmerge_vvm_u32m4(vidx_lastactive, vidx, mask, vl);

            vfloat32m4_t vs = __riscv_vrgather_vv_f32m4(vdd_compressed, vidx_gather, vl);

            vbool8_t mzero = __riscv_vmseq_vx_u32m4_b8(vidx, 0, vl);
            vbool8_t nmask = __riscv_vmnand_mm_b8(mask, mask, vl);
            vbool8_t mfix  = __riscv_vmand_mm_b8(nmask, mzero, vl);
            vs = __riscv_vfmerge_vfm_f32m4(vs, s, mfix, vl);

            vfloat32m4_t vtmp = __riscv_vslidedown_vx_f32m4(vs, vl - 1, vl);
            s = __riscv_vfmv_f_s_f32m4_f32(vtmp);

            vfloat32m4_t vb = __riscv_vfmul_vv_f32m4(vs, vc, vl);
            vb = __riscv_vfadd_vv_f32m4(vb, vd, vl);
            __riscv_vse32_v_f32m4(ptr_b, vb, vl);

            vfloat32m4_t vsp1 = __riscv_vfadd_vf_f32m4(vs, 1.0f, vl);
            vfloat32m4_t ve   = __riscv_vfmul_vv_f32m4(vsp1, vaa0, vl);
            __riscv_vse32_v_f32m4(ptr_e, ve, vl);

            ptr_a   += vl;
            ptr_b   += vl;
            ptr_c   += vl;
            ptr_d   += vl;
            ptr_e   += vl;
            ptr_aa0 += vl;
            avl     -= vl;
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
    real_t t;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl = LEN_1D - 1;
        size_t base = 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[base], vl);
            vfloat32m8_t vt = __riscv_vfmul_vv_f32m8(vc, vd, vl);
            __riscv_vse32_v_f32m8(&c[base], vt, vl);

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[base], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);
            vfloat32m8_t vc1 = __riscv_vle32_v_f32m8(&c[base-1], vl);
            vt = __riscv_vfadd_vv_f32m8(va, vb, vl);
            va = __riscv_vfadd_vv_f32m8(vt, vc1, vl);
            __riscv_vse32_v_f32m8(&a[base], va, vl);
            
            base += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: + topological reorder -- compute c before a: carried flow on c */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D; ++i) {
            real_t t2 = c[i] * d[i];
            c[i] = t2;
            real_t t1 = a[i] + b[i];
            a[i] = t1 + c[i-1];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: scalar renaming -- reused t -> t1, t2; original order */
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        vfloat32m8_t avec, bvec, cvec, temp;
        vbool4_t mask;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            mask = __riscv_vmfgt_vf_f32m8_b4(bvec, 0, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);
            __riscv_vse32_v_f32m8_m(mask, ptr_a, temp, vl);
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m4_t avec, bvec, cvec, dvec, evec, temp;
        vbool8_t mask;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m4(n);
            avec = __riscv_vle32_v_f32m4(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
            evec = __riscv_vle32_v_f32m4(ptr_e, vl);
            mask = __riscv_vmfge_vf_f32m4_b8(evec, t, vl);
            temp = __riscv_vfmacc_vv_f32m4(avec, cvec, dvec, vl);
            __riscv_vse32_v_f32m4_m(mask, ptr_a, temp, vl);
            temp = __riscv_vfmacc_vv_f32m4(bvec, cvec, cvec, vl);
            __riscv_vse32_v_f32m4_m(mask, ptr_b, temp, vl);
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m4_t avec, bvec, cvec, dvec, evec, temp;
        vbool8_t mask;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m4(n);
            avec = __riscv_vle32_v_f32m4(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
            evec = __riscv_vle32_v_f32m4(ptr_e, vl);
            avec = __riscv_vfmacc_vv_f32m4(avec, dvec, evec, vl);
            __riscv_vse32_v_f32m4(ptr_a, avec, vl);
            mask = __riscv_vmflt_vf_f32m4_b8(avec, 0, vl);
            temp = __riscv_vfmacc_vv_f32m4(bvec, dvec, evec, vl);
            __riscv_vse32_v_f32m4_m(mask, ptr_b, temp, vl);
            temp = __riscv_vfmacc_vv_f32m4(cvec, avec, dvec, vl);
            __riscv_vse32_v_f32m4(ptr_c, temp, vl);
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m4_t avec, bvec, cvec, dvec, evec, temp;
        vbool8_t mask, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m4(n);
            avec = __riscv_vle32_v_f32m4(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
            evec = __riscv_vle32_v_f32m4(ptr_e, vl);
            avec = __riscv_vfmacc_vv_f32m4(cvec, evec, dvec, vl);
            __riscv_vse32_v_f32m4(ptr_a, avec, vl);
            mask = __riscv_vmfgt_vf_f32m4_b8(avec, 0, vl);
            temp = __riscv_vfadd_vv_f32m4(avec, bvec, vl);
            __riscv_vse32_v_f32m4_m(mask, ptr_b, temp, vl);
            mask2 = __riscv_vmnot_m_b8(mask, vl);
            temp = __riscv_vfmul_vv_f32m4(dvec, evec, vl);
            __riscv_vse32_v_f32m4_m(mask2, ptr_a, temp, vl);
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
    for (int nl = 0; nl < 10*BENCH_ITERS(iterations, LEN_2D); nl++) {
        int n = LEN_2D;
        size_t vl;
        for (int i = 0; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m1(n - i);
            vfloat32m8_t aa0vec = __riscv_vle32_v_f32m8(&aa[0][i], vl);
            vbool4_t mask = __riscv_vmfgt_vf_f32m8_b4(aa0vec, 0.0f, vl);
            for (int j = 1; j < LEN_2D; j++) {
                vfloat32m8_t aavec = __riscv_vle32_v_f32m8_m(mask, &aa[j-1][i], vl);
                vfloat32m8_t bbvec = __riscv_vle32_v_f32m8_m(mask, &bb[j][i], vl);
                vfloat32m8_t ccvec = __riscv_vle32_v_f32m8_m(mask, &cc[j][i], vl);
                vfloat32m8_t res = __riscv_vfmacc_vv_f32m8_m(mask, aavec, bbvec, ccvec, vl);
                __riscv_vse32_v_f32m8_m(mask, &aa[j][i], res, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: interchange + guard-mask -- guard left for the compiler to if-convert/mask */
    for (int nl = 0; nl < 10*BENCH_ITERS(iterations, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            for (int i = 0; i < LEN_2D; i++) {
                if (aa[0][i] > (real_t)0.)
                    aa[j][i] = aa[j-1][i] + bb[j][i] * cc[j][i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < 10*BENCH_ITERS(iterations, LEN_2D); nl++) {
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
        float *ptr_aa = *aa;
        float *ptr_bb = *bb;
        float *ptr_cc = *cc;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        vfloat32m8_t aavec, bbvec, ccvec, bvec, cvec, dvec, temp;
        size_t n = LEN_2D * LEN_2D;
        for (size_t vl; n > 0; n -= vl, ptr_aa += vl, ptr_bb += vl, ptr_cc += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            aavec = __riscv_vle32_v_f32m8(ptr_aa, vl);
            bbvec = __riscv_vle32_v_f32m8(ptr_bb, vl);
            ccvec = __riscv_vle32_v_f32m8(ptr_cc, vl);
            temp = __riscv_vfmacc_vv_f32m8(aavec, bbvec, ccvec, vl);
             __riscv_vse32_v_f32m8(ptr_aa, temp, vl);
        }
        n = LEN_2D;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            temp = __riscv_vfmacc_vv_f32m8(bvec, cvec, dvec, vl);
            __riscv_vse32_v_f32m8(ptr_a, temp, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: + interchange -- profitability: loop is distance-0, stages improve locality */
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 0; j < LEN_2D; j++)
            for (int i = 0; i < LEN_2D; i++)
                aa[j][i] = aa[j][i] + bb[j][i] * cc[j][i];
        for (int i = 0; i < LEN_2D; i++)
            a[i] = b[i] + c[i] * d[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: distributed */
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        vfloat32m8_t avec, bvec, cvec, dvec, temp;
        size_t n = mid - 1;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);
            __riscv_vse32_v_f32m8(ptr_a, temp, vl);
        }
        n = LEN_1D - mid + 1;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_d += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, bvec, dvec, vl);
            __riscv_vse32_v_f32m8(ptr_a, temp, vl);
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

    initialise_arrays("s277");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    /* distribute: S2 (b[i+1], gated by a[i]<0) must fully complete before S1's guard reads the updated b[i] */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        {
            size_t n = LEN_1D - 1;
            float *ptr_a = a, *ptr_b = b, *ptr_c = c, *ptr_d = d, *ptr_e = e;
            for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
                vl = __riscv_vsetvl_e32m4(n);
                vfloat32m4_t avec = __riscv_vle32_v_f32m4(ptr_a, vl);
                vfloat32m4_t cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
                vfloat32m4_t dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
                vfloat32m4_t evec = __riscv_vle32_v_f32m4(ptr_e, vl);
                vbool8_t mask1 = __riscv_vmflt_vf_f32m4_b8(avec, 0, vl);
                vfloat32m4_t temp = __riscv_vfmacc_vv_f32m4(cvec, dvec, evec, vl);
                __riscv_vse32_v_f32m4_m(mask1, ptr_b + 1, temp, vl);
            }
        }
        {
            size_t n = LEN_1D - 1;
            float *ptr_a = a, *ptr_b = b, *ptr_c = c, *ptr_d = d;
            for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl) {
                vl = __riscv_vsetvl_e32m4(n);
                vfloat32m4_t avec = __riscv_vle32_v_f32m4(ptr_a, vl);
                vfloat32m4_t bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
                vfloat32m4_t cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
                vfloat32m4_t dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
                vbool8_t mask1 = __riscv_vmflt_vf_f32m4_b8(avec, 0, vl);
                vbool8_t mask2 = __riscv_vmflt_vf_f32m4_b8(bvec, 0, vl);
                vbool8_t mask = __riscv_vmand_mm_b8(mask1, mask2, vl);
                vfloat32m4_t temp = __riscv_vfmacc_vv_f32m4(avec, cvec, dvec, vl);
                __riscv_vse32_v_f32m4_m(mask, ptr_a, temp, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 2  /* stage 2: + distribute -- S2 (b producer) before S1 (b consumer), breaks the carried b[i+1]->b[i] guard dep so clang vectorizes each masked loop */
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) if (a[i] < (real_t)0.) b[i+1] = c[i] + d[i] * e[i];
        for (int i = 0; i < LEN_1D-1; i++) if (a[i] < (real_t)0. && b[i] < (real_t)0.) a[i] += c[i] * d[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif TRANSFORM_STAGE >= 1  /* stage 1: goto->if normalization (non-enabling) -- control-flow NORMALIZATION, not an alphabet transform; clang stays SCALAR (guard dep persists) */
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m4_t avec, bvec, cvec, dvec, evec, temp;
        vbool8_t mask1, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m4(n);
            avec = __riscv_vle32_v_f32m4(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
            evec = __riscv_vle32_v_f32m4(ptr_e, vl);
            mask1 = __riscv_vmfgt_vf_f32m4_b8(avec, 0, vl);
            mask2 = __riscv_vmnot_m_b8(mask1, vl);
            temp = __riscv_vfmacc_vv_f32m4(__riscv_vfneg_v_f32m4(cvec, vl), dvec, evec, vl);
            __riscv_vse32_v_f32m4_m(mask1, ptr_c, temp, vl);
            temp = __riscv_vfmacc_vv_f32m4(__riscv_vfneg_v_f32m4(bvec, vl), dvec, evec, vl);
            __riscv_vse32_v_f32m4_m(mask2, ptr_b, temp, vl);
            bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            temp = __riscv_vfmacc_vv_f32m4(bvec, cvec, dvec, vl);
            __riscv_vse32_v_f32m4(ptr_a, temp, vl);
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m4_t avec, bvec, cvec, dvec, evec, temp;
        vbool8_t mask1, mask2, mask3;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m4(n);
            avec = __riscv_vle32_v_f32m4(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
            evec = __riscv_vle32_v_f32m4(ptr_e, vl);
            mask1 = __riscv_vmfgt_vf_f32m4_b8(avec, 0, vl);
            temp = __riscv_vfmacc_vv_f32m4(__riscv_vfneg_v_f32m4(cvec, vl), evec, evec, vl);
            __riscv_vse32_v_f32m4_m(mask1, ptr_c, temp, vl);
            mask2 = __riscv_vmnot_m_b8(mask1, vl);
            temp = __riscv_vfmacc_vv_f32m4(__riscv_vfneg_v_f32m4(bvec, vl), dvec, dvec, vl);
            __riscv_vse32_v_f32m4_m(mask2, ptr_b, temp, vl);
            mask3 = __riscv_vmfgt_vv_f32m4_b8(temp, avec, vl);
            mask1 = __riscv_vmand_mm_b8(mask2, mask3, vl);
            temp = __riscv_vfmacc_vv_f32m4(cvec, dvec, evec, vl);
            __riscv_vse32_v_f32m4_m(mask1, ptr_c, temp, vl);
            bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
            temp = __riscv_vfmacc_vv_f32m4(bvec, cvec, dvec, vl);
            __riscv_vse32_v_f32m4(ptr_a, temp, vl);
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m4_t avec, bvec, cvec, dvec, evec, temp;
        vbool8_t mask, mask1, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m4(n);
            avec = __riscv_vle32_v_f32m4(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
            evec = __riscv_vle32_v_f32m4(ptr_e, vl);
            mask1 = __riscv_vmflt_vf_f32m4_b8(avec, 0, vl);
            mask2 = __riscv_vmfgt_vv_f32m4_b8(bvec, avec, vl);
            mask = __riscv_vmand_mm_b8(mask1, mask2, vl);
            temp = __riscv_vfmacc_vv_f32m4(cvec, dvec, evec, vl);
            __riscv_vse32_v_f32m4_m(mask, ptr_c, temp, vl);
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m4_t avec, bvec, cvec, dvec, evec, temp;
        vbool8_t mask1, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m4(n);
            avec = __riscv_vle32_v_f32m4(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
            evec = __riscv_vle32_v_f32m4(ptr_e, vl);
            mask1 = __riscv_vmfgt_vv_f32m4_b8(avec, bvec, vl);
            temp = __riscv_vfmacc_vv_f32m4(avec, bvec, dvec, vl);
            __riscv_vse32_v_f32m4_m(mask1, ptr_a, temp, vl);
            if (LEN_1D > 10) {
                temp = __riscv_vfmacc_vv_f32m4(cvec, dvec, dvec, vl);
                __riscv_vse32_v_f32m4_m(mask1, ptr_c, temp, vl);
            } else {
                temp = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(dvec, evec, vl), 1., vl);
                __riscv_vse32_v_f32m4_m(mask1, ptr_c, temp, vl);
            }
            mask2 = __riscv_vmnot_m_b8(mask1, vl);
            temp = __riscv_vfmacc_vv_f32m4(avec, evec, evec, vl);
            __riscv_vse32_v_f32m4_m(mask2, ptr_b, temp, vl);
            if (x > 0) {
                temp = __riscv_vfmacc_vv_f32m4(avec, dvec, dvec, vl);
                __riscv_vse32_v_f32m4_m(mask2, ptr_c, temp, vl);
            } else {
                temp = __riscv_vfmacc_vv_f32m4(cvec, evec, evec, vl);
                __riscv_vse32_v_f32m4_m(mask2, ptr_c, temp, vl);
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        vfloat32m8_t avec, bvec, cvec, temp;
        vbool4_t mask;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            mask = __riscv_vmfne_vf_f32m8_b4(bvec, 0., vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);
            __riscv_vse32_v_f32m8_m(mask, ptr_a, temp, vl);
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        vfloat32m8_t avec, bvec, cvec, temp;
        vbool4_t mask;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            mask = __riscv_vmfgt_vv_f32m8_b4(avec, bvec, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);
            __riscv_vse32_v_f32m8_m(mask, ptr_a, temp, vl);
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
    real_t x;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        int i = 0;
        int mid = LEN_1D / 2;
        int n = mid;
        float *ptr_a_read = &a[LEN_1D - 1];
        float *ptr_a_write = a;
        float *ptr_b = b;
        float *ptr_c = c;
        for (size_t vl; n > 0; n -= vl, ptr_a_read -= vl, ptr_a_write += vl, ptr_b += vl, ptr_c += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            vfloat32m8_t avec = __riscv_vlse32_v_f32m8(ptr_a_read, -sizeof(real_t), vl);
            vfloat32m8_t bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t res = __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);
            __riscv_vse32_v_f32m8(ptr_b, res, vl);
            res = __riscv_vfsub_vf_f32m8(res, 1, vl);
            __riscv_vse32_v_f32m8(ptr_a_write, res, vl);
        }
        n = LEN_1D - mid;
        for (size_t vl; n > 0; n -= vl, ptr_a_read -= vl, ptr_a_write += vl, ptr_b += vl, ptr_c += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            vfloat32m8_t avec = __riscv_vlse32_v_f32m8(ptr_a_read, -sizeof(real_t), vl);
            vfloat32m8_t bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t res = __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);
            __riscv_vse32_v_f32m8(ptr_b, res, vl);
            res = __riscv_vfsub_vf_f32m8(res, 1, vl);
            __riscv_vse32_v_f32m8(ptr_a_write, res, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: index-set split */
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
    real_t x;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        int n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;

        for(size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m4(n);
            vfloat32m4_t avec = __riscv_vle32_v_f32m4(ptr_a, vl);
            vfloat32m4_t bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            vfloat32m4_t cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            vfloat32m4_t dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
            vfloat32m4_t evec = __riscv_vle32_v_f32m4(ptr_e, vl);

            vfloat32m4_t res = __riscv_vfmacc_vv_f32m4(evec, avec, dvec, vl);
            vfloat32m4_t res1 = __riscv_vfmacc_vv_f32m4(res, bvec, cvec, vl);

            vfloat32m4_t ares = __riscv_vfsub_vf_f32m4(res1, 1.0f, vl);

            __riscv_vse32_v_f32m4(ptr_a, ares, vl);
            __riscv_vse32_v_f32m4(ptr_b, res1, vl);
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
    int im1;
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        a[0] = (b[0] + b[LEN_1D-1]) * 0.5f;

        size_t avl = LEN_1D - 1;
        size_t i = 1;

        while(avl > 0){
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t bvec = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t bvec_im1 = __riscv_vle32_v_f32m8(&b[i-1], vl);
            vfloat32m8_t res = __riscv_vfadd_vv_f32m8(bvec, bvec_im1, vl);
            res = __riscv_vfmul_vf_f32m8(res, 0.5f, vl);
            __riscv_vse32_v_f32m8(&a[i], res, vl);

            avl -= vl;
            i += vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: peel wraparound */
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

        size_t avl = LEN_1D - 2;
        size_t i = 2;

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t bvec = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t bvec_im1 = __riscv_vle32_v_f32m8(&b[i-1], vl);
            vfloat32m8_t bvec_im2 = __riscv_vle32_v_f32m8(&b[i-2], vl);
            vfloat32m8_t res = __riscv_vfadd_vv_f32m8(bvec, bvec_im1, vl);
            res = __riscv_vfadd_vv_f32m8(res, bvec_im2, vl);
            res = __riscv_vfmul_vf_f32m8(res, 0.333f, vl);
            __riscv_vse32_v_f32m8(&a[i], res, vl);

            avl -= vl;
            i += vl;
        }                   
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: peel wraparound */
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
        size_t n = LEN_1D - 1;
        float a0 = a[0];
        float *ptr_a = a + 1;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            vfloat32m8_t a0vec = __riscv_vfmv_v_f_f32m8(a0, vl);
            __riscv_vse32_v_f32m8(ptr_a, a0vec, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
    
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: peel wraparound -- peel i=0 (a[0]=a[0] no-op), hoist a[0] to a scalar; the rest is a splat */
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        real_t t293 = a[0];
        for (int i = 1; i < LEN_1D; i++) {
            a[i] = t293;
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

    initialise_arrays("s2101");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    // [TSVC RVV] main-diagonal access aa[i][i] has CONSTANT stride (LEN_2D+1) -- use native strided
    //   vlse/vsse, NOT gather/scatter. A gather here inflates real hardware cost (element-serialized)
    //   while spike instret hides it (see feedback: instret-hides-gather). Earlier vluxei was a defect.
    const ptrdiff_t stride = (ptrdiff_t)(LEN_2D + 1) * sizeof(float);
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t avl = LEN_2D;
        float *ptr_aa = (float*)aa;
        float *ptr_bb = (float*)bb;
        float *ptr_cc = (float*)cc;

        while (avl > 0){
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t avec = __riscv_vlse32_v_f32m8(ptr_aa, stride, vl);
            vfloat32m8_t bvec = __riscv_vlse32_v_f32m8(ptr_bb, stride, vl);
            vfloat32m8_t cvec = __riscv_vlse32_v_f32m8(ptr_cc, stride, vl);

            avec = __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);

            __riscv_vsse32_v_f32m8(ptr_aa, stride, avec, vl);

            ptr_aa += vl * (LEN_2D + 1);
            ptr_bb += vl * (LEN_2D + 1);
            ptr_cc += vl * (LEN_2D + 1);
            avl -= vl;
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

    initialise_arrays("s2102");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    const uint32_t stride_bytes = (LEN_2D+1)*sizeof(float);
    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        for(int i = 0;i < LEN_2D; i++){
            size_t avl = LEN_2D;
            size_t j =0;

            while(avl > 0){
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t zero = __riscv_vfmv_v_f_f32m8(0., vl);
                __riscv_vse32_v_f32m8(&aa[i][j], zero, vl);
                j += vl;
                avl -= vl;
            }
        }
        // [TSVC RVV] diagonal write aa[i][i]=1 has CONSTANT stride (LEN_2D+1) -- strided vsse, not
        //   scatter (see feedback: instret-hides-gather).
        size_t avl = LEN_2D;
        float *ptr_aa = (float*)aa;

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t one = __riscv_vfmv_v_f_f32m8(1.0f, vl);
            __riscv_vsse32_v_f32m8(ptr_aa, (ptrdiff_t)stride_bytes, one, vl);

            ptr_aa += vl * (LEN_2D + 1);
            avl -= vl;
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

    initialise_arrays("s2111");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    const ptrdiff_t stride_bytes = (LEN_2D - 1) * sizeof(float);

    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {

        for (int d = 2; d <= 2*(LEN_2D-1); d++) {
            int j_lo = (d <= LEN_2D) ? 1           : (d - LEN_2D + 1);
            int j_hi = (d <= LEN_2D) ? (d - 1)     : (LEN_2D - 1);

            int diag_len = j_hi - j_lo + 1;
            if (diag_len <= 0) continue;

            float *ptr_dst  = &aa[j_lo][d - j_lo];
            float *ptr_left = &aa[j_lo][d - j_lo - 1];
            float *ptr_up   = &aa[j_lo - 1][d - j_lo];

            int avl = diag_len;
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);

                vfloat32m8_t left = __riscv_vlse32_v_f32m8(ptr_left, stride_bytes, vl);
                vfloat32m8_t up   = __riscv_vlse32_v_f32m8(ptr_up,   stride_bytes, vl);

                vfloat32m8_t res  = __riscv_vfadd_vv_f32m8(left, up, vl);
                // reciprocal-multiply to match clang's -ffast-math lowering of /1.9 (exact checksum
                // parity with base/stage) and shave a divide; the strided m8 strategy is kept as the
                // ceiling -- it is 3.5x faster than clang's auto-vec of the skewed form.
                res = __riscv_vfmul_vf_f32m8(res, 1.0f / 1.9f, vl);

                __riscv_vsse32_v_f32m8(ptr_dst, stride_bytes, res, vl);

                ptr_left += vl * (LEN_2D - 1);
                ptr_up   += vl * (LEN_2D - 1);
                ptr_dst  += vl * (LEN_2D - 1);
                avl      -= vl;
            }
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: wavefront-skewed */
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
        float *ptr_a = a;
        size_t vl;

        vfloat32m8_t avec, vsum;
        vfloat32m1_t vzero, vred;

        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        for (; n > 0; n -= vl, ptr_a += vl){
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            vsum = __riscv_vfadd_vv_f32m8(vsum, avec, vl);
        }

        vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);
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

    initialise_arrays("s31111");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t sum;
    for (int nl = 0; nl < BENCH_ITERS(2000, 1); nl++) {
        /* 32 contiguous elements fit one m8 group (vlmax>=32 for VLEN>=128):
           load once and reduce -- no accumulator, no zero-init. */
        size_t vl = __riscv_vsetvl_e32m8(32);
        vfloat32m8_t v = __riscv_vle32_v_f32m8(a, vl);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(v, __riscv_vfmv_v_f_f32m1(0.0f, 1), vl);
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
        float *ptr_a = a;
        size_t vl;

        vfloat32m8_t avec, vprod;
        size_t vlmax = __riscv_vsetvlmax_e32m8();

        vprod = __riscv_vfmv_v_f_f32m8(1.0f, vlmax);

        for (; n > 0; n -= vl, ptr_a += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            vprod = __riscv_vfmul_vv_f32m8(vprod, avec, vl);
        }

        float temp[vlmax];
        __riscv_vse32_v_f32m8(temp, vprod, vlmax);

        prod = 1.0f;
        for (size_t i = 0; i < vlmax; i++) {
            prod *= temp[i];
        }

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
        float *ptr_a = a;
        float *ptr_b = b;
        size_t vl;

        vfloat32m8_t avec, bvec, vsum;
        vfloat32m1_t vzero, vred;

        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        for (; n > 0; n -= vl, ptr_a += vl, ptr_b += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            vsum = __riscv_vfmacc_vv_f32m8(vsum, avec, bvec, vl);
        }

        vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);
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
        float *ptr_a = a;
        size_t vl;

        vfloat32m8_t avec, vmax;
        vfloat32m1_t vinit, vred;

        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vmax = __riscv_vfmv_v_f_f32m8(a[0], vlmax);

        for (; n > 0; n -= vl, ptr_a += vl){
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            vmax = __riscv_vfmax_vv_f32m8(vmax, avec, vl);
        }

        vinit = __riscv_vfmv_v_f_f32m1(a[0], 1);
        vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);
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
        float *ptr_a = a;
        size_t vl;

        vfloat32m8_t avec, vmax;
        vfloat32m1_t vinit, vred;

        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vmax = __riscv_vfmv_v_f_f32m8(a[0], vlmax);

        for (; n > 0; n -= vl, ptr_a += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            vmax = __riscv_vfmax_vv_f32m8(vmax, avec, vl);
        }

        vinit = __riscv_vfmv_v_f_f32m1(a[0], 1);
        vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);
        x = __riscv_vfmv_f_s_f32m1_f32(vred);

        size_t base = 0;
        size_t chunk_vl = 0;

        n = LEN_1D;
        ptr_a = a;

        for (; n > 0; n -= vl, ptr_a += vl, base += vl) {

            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);

            vbool4_t mask = __riscv_vmfeq_vf_f32m8_b4(avec, x, vl);

            if (__riscv_vcpop_m_b4(mask, vl) > 0) {
                chunk_vl = vl;
                break;
            }
        }

        index = 0;

        for (size_t j = 0; j < chunk_vl; j++) {
            if (a[base + j] == x) {
                index = base + j;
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
        float *ptr_a = a;
        size_t vl;

        vfloat32m8_t avec, vmin;
        vfloat32m1_t vinit, vred;

        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vmin = __riscv_vfmv_v_f_f32m8(a[0], vlmax);

        for(; n > 0; n -= vl, ptr_a += vl){
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            vmin = __riscv_vfmin_vv_f32m8(vmin, avec, vl);
        }

        vinit = __riscv_vfmv_v_f_f32m1(a[0], 1);
        vred = __riscv_vfredmin_vs_f32m8_f32m1(vmin, vinit, vlmax);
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

    initialise_arrays("s317");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    real_t q;
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        /* m4: two live vectors fit in 8/32 regs (m8 would spill); product has no
           reduction instruction, so tree-reduce the lanes in-register (no memory). */
        size_t vlmax = __riscv_vsetvlmax_e32m4();
        vfloat32m4_t vprod   = __riscv_vfmv_v_f_f32m4(1.0f,  vlmax);
        vfloat32m4_t vfactor = __riscv_vfmv_v_f_f32m4(0.99f, vlmax);

        size_t n = LEN_1D / 2;
        while (n >= vlmax) {
            vprod = __riscv_vfmul_vv_f32m4(vprod, vfactor, vlmax);
            n -= vlmax;
        }
        for (size_t half = vlmax >> 1; half > 0; half >>= 1)
            vprod = __riscv_vfmul_vv_f32m4(vprod, __riscv_vslidedown_vx_f32m4(vprod, half, vlmax), half);
        q = __riscv_vfmv_f_s_f32m4_f32(vprod);

        for (size_t i = 0; i < n; i++) q *= 0.99f;   /* tail < vlmax */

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

    int k, index;
    real_t max, chksum;

    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++){
        size_t n = LEN_1D;
        float *ptr_a = a;
        size_t vl;
        size_t base = 0;
        size_t byte_stride = inc * sizeof(real_t);
        max = fabsf(a[0]);

        for(; n > 0; n -= vl, ptr_a += vl*inc, base += vl){
            vl = __riscv_vsetvl_e32m8(n);
            vfloat32m8_t avec = __riscv_vlse32_v_f32m8(ptr_a, byte_stride, vl);
            vfloat32m8_t vabs_avec =__riscv_vfsgnjx_vv_f32m8(avec, avec, vl);
            vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(max, 1);
            vfloat32m1_t vred = __riscv_vfredmax_vs_f32m8_f32m1(vabs_avec, vinit, vl);
            float temp = __riscv_vfmv_f_s_f32m1_f32(vred);

            if (temp > max) {
                max = temp;
            }
        }
        n = LEN_1D;
        ptr_a = a;
        base = 0;
        index = 0;

        for (; n > 0; n -= vl, ptr_a += vl*inc, base += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            vfloat32m8_t avec = __riscv_vlse32_v_f32m8(ptr_a, byte_stride, vl);
            vfloat32m8_t vabs_avec =__riscv_vfsgnjx_vv_f32m8(avec, avec, vl);
            vbool4_t mask = __riscv_vmfeq_vf_f32m8_b4(vabs_avec, max, vl);
            long long first = __riscv_vfirst_m_b4(mask, vl);
            
            if (first >= 0) {
                index = base + (size_t)first;
                break;
            }
        }
        chksum = max + (real_t) index;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }
    BENCH_STOP(func_args);
    return max + index + 1;
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: goto->if normalization (non-enabling) -- does NOT enable clang; the argmax index reduction is the binding gap */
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
        size_t n =LEN_1D;
        float *ptr_a = a, *ptr_b = b, *ptr_c = c, *ptr_d = d, *ptr_e = e;
        size_t vl;

        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
        vfloat32m8_t avec, bvec, cvec, dvec, evec;
        vfloat32m1_t vzero, vred;

        for (; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            evec = __riscv_vle32_v_f32m8(ptr_e, vl);

            avec = __riscv_vfadd_vv_f32m8(cvec, dvec, vl);
            bvec = __riscv_vfadd_vv_f32m8(cvec, evec, vl);

            vsum = __riscv_vfadd_vv_f32m8(vsum, avec, vl);
            vsum = __riscv_vfadd_vv_f32m8(vsum, bvec, vl);
        }

        vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);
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
            float *ptr = &aa[i][0];
            size_t vl;

            vfloat32m8_t avec, vmax;
            vfloat32m1_t vinit, vred;

            size_t vlmax = __riscv_vsetvlmax_e32m8();
            vmax = __riscv_vfmv_v_f_f32m8(aa[i][0], vlmax);

            for (; n > 0; n -= vl, ptr += vl) {
                vl = __riscv_vsetvl_e32m8(n);
                avec = __riscv_vle32_v_f32m8(ptr, vl);
                vmax = __riscv_vfmax_vv_f32m8(vmax, avec, vl);
            }

            vinit = __riscv_vfmv_v_f_f32m1(aa[i][0], 1);
            vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);
            real_t row_max = __riscv_vfmv_f_s_f32m1_f32(vred);

            size_t base = 0;
            size_t chunk_vl = 0;

            n = LEN_2D;
            ptr = &aa[i][0];

            for(;n>0; n-=vl, ptr+=vl, base+=vl){
                vl = __riscv_vsetvl_e32m8(n);
                avec = __riscv_vle32_v_f32m8(ptr, vl);
                vbool4_t mask = __riscv_vmfeq_vf_f32m8_b4(avec, row_max, vl);

                if (__riscv_vcpop_m_b4(mask, vl) > 0) {
                    chunk_vl = vl;
                    break;
                }
            }
            
            int y_row = 0;
            for(size_t j = 0; j < chunk_vl; j++) {
                if (aa[i][base + j] == row_max) {
                    y_row = base + j;
                    break;
                }
            }

            if(row_max>max){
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
            float *ptr = &aa[i][0];
            size_t vl;
            for (; n > 0; n -= vl, ptr += vl) {
                vl = __riscv_vsetvl_e32m8(n);
                vfloat32m8_t avec = __riscv_vle32_v_f32m8(ptr, vl);
                vmax = __riscv_vfmax_vv_f32m8(vmax, avec, vl);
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
        size_t n =LEN_1D;
        float *ptr_a = a;
        size_t vl;

        vfloat32m8_t avec, vsum;
        vfloat32m1_t vinit, vred;
        vbool4_t mask;

        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        for(; n > 0; n -= vl, ptr_a += vl){
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);

            mask = __riscv_vmfgt_vf_f32m8_b4(avec, 0.0f, vl);
            vsum = __riscv_vfadd_vv_f32m8_m(mask, vsum, avec, vl);
        }
        vinit = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vinit, vlmax);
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
    float carries[LEN_1D / 32 + 1];

    real_t sum = 0.0f;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {

        size_t num_chunks = 0;
        real_t running = 0.0f;
        for (size_t i = 0; i < LEN_1D; ) {
            size_t vl = __riscv_vsetvl_e32m8(LEN_1D - i);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);

            carries[num_chunks++] = running;

            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t vchunk_sum = __riscv_vfredusum_vs_f32m8_f32m1(va, vzero, vl);
            running += __riscv_vfmv_f_s_f32m1_f32(vchunk_sum);
            i += vl;
        }
        sum = running;

        size_t chunk_idx = 0;
        for (size_t i = 0; i < LEN_1D; ) {
            size_t vl = __riscv_vsetvl_e32m8(LEN_1D - i);
            vfloat32m8_t v = __riscv_vle32_v_f32m8(&a[i], vl);

            vfloat32m8_t zero = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            for (size_t step = 1; step < vl; step <<= 1) {
                vfloat32m8_t shifted = __riscv_vslideup_vx_f32m8(zero, v, step, vl);
                v = __riscv_vfadd_vv_f32m8(v, shifted, vl);
            }

            v = __riscv_vfadd_vf_f32m8(v, carries[chunk_idx++], vl);
            __riscv_vse32_v_f32m8(&b[i], v, vl);
            i += vl;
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
        max = fabsf(a[0]);
        size_t n = LEN_1D;
        float *ptr_a = a;
        size_t vl;

        vfloat32m8_t avec, vmax;
        vfloat32m1_t vinit, vred;

        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vmax = __riscv_vfmv_v_f_f32m8(fabsf(a[0]), vlmax);

        for (; n > 0; n -= vl, ptr_a += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vabs_avec =__riscv_vfsgnjx_vv_f32m8(avec, avec, vl);
            vmax = __riscv_vfmax_vv_f32m8(vmax, vabs_avec, vl);
        }

        vinit = __riscv_vfmv_v_f_f32m1(fabsf(a[0]), 1);
        vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);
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
        real_t prev = a[0];
        size_t avl = LEN_1D - 1;
        real_t *ptr_a = &a[1];
        real_t *ptr_b = &b[1];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m4(avl);

            vfloat32m4_t vc = __riscv_vle32_v_f32m4(ptr_a, vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(ptr_b, vl);

            for (size_t s = 1; s < vl; s *= 2) {
                vfloat32m4_t vc_zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                vfloat32m4_t vd_one  = __riscv_vfmv_v_f_f32m4(1.0f, vl);
                vfloat32m4_t vc_slid = __riscv_vslideup_vx_f32m4(vc_zero, vc, s, vl);
                vfloat32m4_t vd_slid = __riscv_vslideup_vx_f32m4(vd_one, vd, s, vl);

                vc = __riscv_vfmacc_vv_f32m4(vc, vd, vc_slid, vl);
                vd = __riscv_vfmul_vv_f32m4(vd, vd_slid, vl);
            }

            vfloat32m4_t vresult = __riscv_vfmacc_vf_f32m4(vc, prev, vd, vl);
            __riscv_vse32_v_f32m4(ptr_a, vresult, vl);

            vfloat32m4_t vlast = __riscv_vslidedown_vx_f32m4(vresult, vl - 1, vl);
            prev = __riscv_vfmv_f_s_f32m4_f32(vlast);

            ptr_a += vl;
            ptr_b += vl;
            avl -= vl;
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

        size_t avl = LEN_1D - 2;
        real_t *ptr_a = &a[2];
        real_t *ptr_b = &b[2];
        real_t *ptr_c = &c[2];

        while(avl > 0){
            size_t vl = __riscv_vsetvl_e32m2(avl);
            real_t prev0_before_chunk = prev0;

            vfloat32m2_t va = __riscv_vle32_v_f32m2(ptr_a, vl);
            vfloat32m2_t vb = __riscv_vle32_v_f32m2(ptr_b, vl);
            vfloat32m2_t vc = __riscv_vle32_v_f32m2(ptr_c, vl);
            vfloat32m2_t vA0 = va;
            vfloat32m2_t vA1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            vfloat32m2_t vM00 = vb;
            vfloat32m2_t vM01 = vc;
            vfloat32m2_t vM10 = __riscv_vfmv_v_f_f32m2(1.0f, vl);
            vfloat32m2_t vM11 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

            vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            vfloat32m2_t one  = __riscv_vfmv_v_f_f32m2(1.0f, vl);
            for (size_t s = 1; s < vl; s *= 2) {
                vfloat32m2_t sA0  = __riscv_vslideup_vx_f32m2(zero, vA0,  s, vl);
                vfloat32m2_t sA1  = __riscv_vslideup_vx_f32m2(zero, vA1,  s, vl);
                
                vfloat32m2_t sM00 = __riscv_vslideup_vx_f32m2(one,  vM00, s, vl);
                vfloat32m2_t sM01 = __riscv_vslideup_vx_f32m2(zero, vM01, s, vl);
                vfloat32m2_t sM10 = __riscv_vslideup_vx_f32m2(zero, vM10, s, vl);
                vfloat32m2_t sM11 = __riscv_vslideup_vx_f32m2(one,  vM11, s, vl);

                vfloat32m2_t newA0 = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(vA0, vM00, sA0, vl), vM01, sA1, vl);
                vfloat32m2_t newA1 = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(vA1, vM10, sA0, vl), vM11, sA1, vl);

                vfloat32m2_t newM00 = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(vM00, sM00, vl), vM01, sM10, vl);
                vfloat32m2_t newM01 = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(vM00, sM01, vl), vM01, sM11, vl);
                vfloat32m2_t newM10 = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(vM10, sM00, vl), vM11, sM10, vl);
                vfloat32m2_t newM11 = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(vM10, sM01, vl),vM11, sM11, vl);

                vA0 = newA0; vA1 = newA1;
                vM00 = newM00; vM01 = newM01;
                vM10 = newM10; vM11 = newM11;
            }
            vfloat32m2_t vresult = __riscv_vfmacc_vf_f32m2(__riscv_vfmacc_vf_f32m2(vA0, prev0, vM00, vl), prev1, vM01, vl);
            __riscv_vse32_v_f32m2(ptr_a, vresult, vl);

            prev0 = ptr_a[vl - 1];
            prev1 = (vl >= 2) ? ptr_a[vl - 2] : prev0_before_chunk;

            ptr_a += vl;
            ptr_b += vl;
            ptr_c += vl;
            avl -= vl;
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
        real_t prev = b[0];
        size_t avl  = LEN_1D - 1;
        real_t *ptr_a = &a[1];
        real_t *ptr_b = &b[1];
        real_t *ptr_c = &c[1];
        real_t *ptr_d = &d[1];
        real_t *ptr_e = &e[1];

        while(avl > 0){
            size_t vl = __riscv_vsetvl_e32m4(avl);

            vfloat32m4_t vc = __riscv_vle32_v_f32m4(ptr_c, vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(ptr_d, vl);
            vfloat32m4_t ve = __riscv_vle32_v_f32m4(ptr_e, vl);

            vfloat32m4_t vsum = __riscv_vfadd_vv_f32m4(vd, ve, vl);
            vsum = __riscv_vfmul_vv_f32m4(vc, vsum, vl);

            for(size_t s = 1; s < vl; s *= 2){
                vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                vfloat32m4_t slid = __riscv_vslideup_vx_f32m4(zero, vsum, s, vl);
                vsum = __riscv_vfadd_vv_f32m4(vsum, slid, vl);
            }

            vfloat32m4_t vb_result = __riscv_vfadd_vf_f32m4(vsum, prev, vl);

            vfloat32m4_t vb_prev  = __riscv_vfmv_v_f_f32m4(prev, vl);
            vfloat32m4_t vb_shift = __riscv_vslideup_vx_f32m4(vb_prev, vb_result, 1, vl);
            vfloat32m4_t va_result = __riscv_vfmacc_vv_f32m4(vb_shift, vc, vd, vl);

            __riscv_vse32_v_f32m4(ptr_b, vb_result, vl);
            __riscv_vse32_v_f32m4(ptr_a, va_result, vl);

            vfloat32m4_t vlast = __riscv_vslidedown_vx_f32m4(vb_result, vl - 1, vl);
            prev = __riscv_vfmv_f_s_f32m4_f32(vlast);

            ptr_a += vl; ptr_b += vl; ptr_c += vl;
            ptr_d += vl; ptr_e += vl;
            avl   -= vl;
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
        size_t vl;
        for (int i = LEN_1D; i > 0;) {
            vl = __riscv_vsetvl_e32m8(i);
            i -= vl;
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
            vbool4_t mask = __riscv_vmflt_vf_f32m8_b4(va, 0.0, vl);
            if (__riscv_vcpop_m_b4(mask, vl) > 0) {
                for (int k = i + vl - 1; k >= i; k--) {
                    if (a[k] < (real_t)0.) {
                        j = k; break;
                    }
                }
            }
            if (j != -1) break;
        }
        chksum = (real_t) j;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }

    BENCH_STOP(func_args);
    return j+1;
#else  /* staged scalar source */
    int j;
    real_t chksum;
#if TRANSFORM_STAGE >= 1  /* stage 1: reduction rewrite (last-index -> max) -- match indices are monotone so last match == max match; exposes the masked index-max reduction */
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
        int n = LEN_1D;
        float *ptr_a = a;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            vfloat32m8_t avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            vbool4_t mask = __riscv_vmfgt_vf_f32m8_b4(avec, t, vl);
            long first = __riscv_vfirst_m_b4(mask, vl);
            if (first != -1) {
                index = (LEN_1D - n) + (int)first;
                vfloat32m8_t v_target = __riscv_vslidedown_vx_f32m8(avec, first, vl);
                value = __riscv_vfmv_f_s_f32m8_f32(v_target);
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
#if TRANSFORM_STAGE >= 1  /* stage 1: exit-conversion (find-first split) -- goto-with-data becomes an empty-body find-first scan; index/value extracted after the loop */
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
    for(int nl=0;nl<iterations;nl++){
        int j = 0;
        int i = 0;
        while(i<LEN_1D){
            size_t vl = __riscv_vsetvl_e32m8((size_t)(LEN_1D - i));

            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);

            vbool4_t vmask = __riscv_vmfgt_vf_f32m8_b4(vb, 0.0f, vl);

            vfloat32m8_t res = __riscv_vcompress_vm_f32m8(vb, vmask, vl);
                      
            unsigned long k = __riscv_vcpop_m_b4(vmask, vl);

            if(k > 0){
                __riscv_vse32_v_f32m8(&a[j], res, k);
                j += (int)k;
            }
            
            i += (int)vl;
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
        int j = 0;
        size_t i = 0;

        while(i<LEN_1D){
            size_t vl = __riscv_vsetvl_e32m4(LEN_1D - i);

            vfloat32m4_t va = __riscv_vle32_v_f32m4(&a[i], vl);

            vbool8_t mask = __riscv_vmfgt_vf_f32m4_b8(va, 0.0f, vl);

            size_t k = __riscv_vcpop_m_b8(mask, vl);

            vuint32m4_t vzero = __riscv_vmv_v_x_u32m4(0, vl);
            vuint32m4_t vone = __riscv_vmv_v_x_u32m4(1, vl);
            vuint32m4_t prefix = __riscv_vmerge_vvm_u32m4(vzero, vone, mask, vl);

            for(size_t step = 1; step < vl; step<<=1){
                vuint32m4_t shifted = __riscv_vslideup_vx_u32m4(vzero, prefix, step, vl);
                vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
                vbool8_t active = __riscv_vmsgeu_vx_u32m4_b8(vid, step, vl);
                prefix = __riscv_vadd_vv_u32m4_m(active, prefix, shifted, vl);
            }
            vuint32m4_t rank = __riscv_vsub_vx_u32m4(prefix, 1, vl);
            vuint32m4_t raw_idx = __riscv_vadd_vx_u32m4(rank, j, vl);

            vuint32m4_t idx = __riscv_vmerge_vvm_u32m4(vzero, raw_idx, mask, vl);

            vuint32m4_t offset = __riscv_vsll_vx_u32m4(idx, 2, vl);
            vfloat32m4_t vb = __riscv_vluxei32_v_f32m4(&b[0], offset, vl);

            vfloat32m4_t vout =__riscv_vmerge_vvm_f32m4(va, vb, mask, vl);

            __riscv_vse32_v_f32m4(&a[i], vout, vl);

            j += (int)k;
            i += vl;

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
    ptrdiff_t stride = (ptrdiff_t)(LEN_2D * sizeof(real_t));

    for (int nl = 0; nl < 10*(BENCH_ITERS(1, 2)); nl++) {
        int out = 0;

        for(int i = 0; i<LEN_2D; i++){
            int j = 0;
            while(j<LEN_2D){
                size_t vl = __riscv_vsetvl_e32m8((size_t)(LEN_2D - j));

                vfloat32m8_t va = __riscv_vlse32_v_f32m8(&aa[j][i], stride, vl);
                vfloat32m8_t vb = __riscv_vlse32_v_f32m8(&bb[j][i], stride, vl);

                vbool4_t vmask = __riscv_vmfgt_vf_f32m8_b4(vb, 0.0f, vl);

                vfloat32m8_t packed = __riscv_vcompress_vm_f32m8(va, vmask, vl);

                size_t k = __riscv_vcpop_m_b4(vmask, vl);

                if(k > 0){
                    __riscv_vse32_v_f32m8(&flat_2d_array[out], packed, k);
                    out += (int)k;
                }
                j += (int)vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            va = __riscv_vfmacc_vf_f32m8(va, alpha, vb, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            avl   -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    real_t alpha = c[0];
#if TRANSFORM_STAGE >= 1  /* stage 1: rerolled -- fold the 5-wide stride-5 unroll back to one saxpy/iter (5 | LEN_1D; identical index set and order) */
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vc, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            ptr_c += vl;
            avl   -= vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, __riscv_vsetvlmax_e32m8());

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vsum = __riscv_vfmacc_vv_f32m8(vsum, va, vb, vl);

            ptr_a += vl;
            ptr_b += vl;
            avl   -= vl;
        }
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vres  = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, __riscv_vsetvlmax_e32m8());
        dot = __riscv_vfmv_f_s_f32m1_f32(vres);
        dummy(a, b, c, d, e, aa, bb, cc, dot);
    }

    BENCH_STOP(func_args);
    return dot;
#else  /* staged scalar source */
    real_t dot;
#if TRANSFORM_STAGE >= 1  /* stage 1: rerolled -- 5-term sum chain folded to dot += a[i]*b[i] (reassociates; relaxed checker) */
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        int    *ptr_ip = &ip[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vuint32m8_t vindex = __riscv_vle32_v_u32m8((uint32_t *)ptr_ip, vl);
            vindex = __riscv_vsll_vx_u32m8(vindex, 2, vl);
            vfloat32m8_t vb = __riscv_vloxei32_v_f32m8(b, vindex, vl);
            va = __riscv_vfmacc_vf_f32m8(va, alpha, vb, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a  += vl;
            ptr_ip += vl;
            avl    -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
    int * __restrict__ ip = func_args->arg_info;

    real_t alpha = c[0];
#if TRANSFORM_STAGE >= 1  /* stage 1: rerolled -- gather saxpy a[i] += alpha*b[ip[i]] (5 | LEN_1D; identical index set and order) */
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
        
        size_t avl = LEN_1D - 1;
        real_t* ptr_xx = xx;
        real_t* ptr_yy = yy + 1;
        real_t* ptr_a = a;
        while (avl > 0)
        {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vyy = __riscv_vle32_v_f32m8(ptr_yy, vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vxx = __riscv_vfadd_vv_f32m8(vyy, va, vl);
            __riscv_vse32_v_f32m8(ptr_xx, vxx, vl);
            ptr_xx += vl;
            ptr_yy += vl;
            ptr_a += vl;
            avl -= vl;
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
        size_t avl = LEN_1D/2;
        real_t* ptr_xx = xx;
        real_t* ptr_b = b;
        real_t* ptr_a = a;
        while (avl > 0)
        {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vxx = __riscv_vle32_v_f32m8(ptr_xx, vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vb = __riscv_vfadd_vv_f32m8(vxx, va, vl);
            __riscv_vse32_v_f32m8(ptr_b, vb, vl);
            ptr_xx += vl;
            ptr_b += vl;
            ptr_a += vl;
            avl -= vl;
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
        size_t avl = LEN_1D;
        real_t* ptr_xx = xx;
        real_t* ptr_flat_2d_array = flat_2d_array + 8;
        real_t* ptr_a = a;
        while (avl > 0)
        {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vflat_2d_array = __riscv_vle32_v_f32m8(ptr_flat_2d_array, vl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vxx = __riscv_vfadd_vv_f32m8(vflat_2d_array, va, vl);
            __riscv_vse32_v_f32m8(ptr_xx, vxx, vl);
            ptr_xx += vl;
            ptr_flat_2d_array += vl;
            ptr_a += vl;
            avl -= vl;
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
    int vl = 64;
    xx = flat_2d_array + vl;

    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t avl = LEN_1D - 1;
        real_t* ptr_xx = xx;
        real_t* ptr_a = a;
        real_t* ptr_flat_2d_array = flat_2d_array + 1;
        while (avl > 0) {
            size_t vlm = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vxx = __riscv_vle32_v_f32m8(ptr_xx, vlm);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vlm);
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vxx, va, vlm);
            __riscv_vse32_v_f32m8(ptr_flat_2d_array, vres, vlm);
            ptr_xx += vlm;
            ptr_a += vlm;
            ptr_flat_2d_array += vlm;
            avl -= vlm;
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

    initialise_arrays("s424");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    int vl = 63;
    xx = flat_2d_array + vl;

    for (int nl = 0; nl < BENCH_ITERS(1, 4); nl++) {
        size_t avl = LEN_1D - 1;
        real_t *ptr_xx = xx + 1;
        real_t *ptr_f2da = flat_2d_array;
        real_t *ptr_a = a;
        /* overlap distance 64: cap strip at 64 (also <= vlmax); vsetvl hoisted, no per-iter branch */
        size_t strip = __riscv_vsetvl_e32m8(64);
        for (; avl >= strip; avl -= strip) {
            vfloat32m8_t vf2da = __riscv_vle32_v_f32m8(ptr_f2da, strip);
            vfloat32m8_t va    = __riscv_vle32_v_f32m8(ptr_a, strip);
            __riscv_vse32_v_f32m8(ptr_xx, __riscv_vfadd_vv_f32m8(vf2da, va, strip), strip);
            ptr_xx += strip; ptr_f2da += strip; ptr_a += strip;
        }
        if (avl) {                                 /* tail < strip (< 64) */
            size_t mvl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vf2da = __riscv_vle32_v_f32m8(ptr_f2da, mvl);
            vfloat32m8_t va    = __riscv_vle32_v_f32m8(ptr_a, mvl);
            __riscv_vse32_v_f32m8(ptr_xx, __riscv_vfadd_vv_f32m8(vf2da, va, mvl), mvl);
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            va = __riscv_vfadd_vv_f32m8(va, vb, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            avl   -= vl;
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        vfloat32m4_t avec, bvec, cvec, dvec, temp;
        vbool8_t mask1, mask2, mask3;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl) {
            vl = __riscv_vsetvl_e32m4(n);
            avec = __riscv_vle32_v_f32m4(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
            mask1 = __riscv_vmflt_vf_f32m4_b8(dvec, 0., vl);
            temp = __riscv_vfmacc_vv_f32m4(avec, bvec, cvec, vl);
            __riscv_vse32_v_f32m4_m(mask1, ptr_a, temp, vl);
            mask2 = __riscv_vmfeq_vf_f32m4_b8(dvec, 0., vl);
            temp = __riscv_vfmacc_vv_f32m4(avec, bvec, bvec, vl);
            __riscv_vse32_v_f32m4_m(mask2, ptr_a, temp, vl);
            mask3 = __riscv_vmfgt_vf_f32m4_b8(dvec, 0., vl);
            temp = __riscv_vfmacc_vv_f32m4(avec, cvec, cvec, vl);
            __riscv_vse32_v_f32m4_m(mask3, ptr_a, temp, vl);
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        int *ptr_indx = indx;
        vfloat32m4_t avec, bvec, cvec, dvec, evec, temp;
        vint32m4_t ivec;
        vbool8_t mask;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m4(n);
            avec = __riscv_vle32_v_f32m4(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
            evec = __riscv_vle32_v_f32m4(ptr_e, vl);
            ivec = __riscv_vle32_v_i32m4(ptr_indx, vl);
            mask = __riscv_vmseq_vx_i32m4_b8(ivec, 1, vl);
            temp = __riscv_vfmacc_vv_f32m4(avec, bvec, bvec, vl);
            __riscv_vse32_v_f32m4_m(mask, ptr_a, temp, vl);
            mask = __riscv_vmseq_vx_i32m4_b8(ivec, 2, vl);
            temp = __riscv_vfmacc_vv_f32m4(avec, cvec, cvec, vl);
            __riscv_vse32_v_f32m4_m(mask, ptr_a, temp, vl);
            mask = __riscv_vmseq_vx_i32m4_b8(ivec, 3, vl);
            temp = __riscv_vfmacc_vv_f32m4(avec, dvec, dvec, vl);
            __riscv_vse32_v_f32m4_m(mask, ptr_a, temp, vl);
            mask = __riscv_vmseq_vx_i32m4_b8(ivec, 4, vl);
            temp = __riscv_vfmacc_vv_f32m4(avec, evec, evec, vl);
            __riscv_vse32_v_f32m4_m(mask, ptr_a, temp, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: block if-conversion (switch -> guarded assignments) -- MEASURED load-bearing for gcc (enables at d1), so alphabet #11, not free normalization; unmatched index falls to the b-branch like the original switch fall-through */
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        vfloat32m4_t avec, bvec, cvec, dvec, temp;
        vbool8_t mask1, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl) {
            vl = __riscv_vsetvl_e32m4(n);
            avec = __riscv_vle32_v_f32m4(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
            mask1 = __riscv_vmfle_vf_f32m4_b8(dvec, 0, vl);
            mask2 = __riscv_vmnot_m_b8(mask1, vl);
            temp = __riscv_vfmacc_vv_f32m4(avec, bvec, cvec, vl);
            __riscv_vse32_v_f32m4_m(mask1, ptr_a, temp, vl);
            temp = __riscv_vfmacc_vv_f32m4(avec, bvec, bvec, vl);
            __riscv_vse32_v_f32m4_m(mask2, ptr_a, temp, vl);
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
        for (int i = 0; i < LEN_1D; ) {
            size_t vl = __riscv_vsetvl_e32m2(LEN_1D - i);
            vfloat32m2_t vb = __riscv_vle32_v_f32m2(&b[i], vl);
            vfloat32m2_t vc = __riscv_vle32_v_f32m2(&c[i], vl);
            vfloat32m2_t vs = Sleef_sinfx_u10rvvm2(vb);
            vfloat32m2_t vco = Sleef_cosfx_u10rvvm2(vc);
            __riscv_vse32_v_f32m2(&a[i], __riscv_vfadd_vv_f32m2(vs, vco, vl), vl);
            i += (int)vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];
        uint32_t base = 0;

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);

            vuint32m8_t vid = __riscv_vid_v_u32m8(vl);
            vid = __riscv_vadd_vx_u32m8(vid, base + 1, vl);
            vfloat32m8_t vi = __riscv_vfcvt_f_xu_v_f32m8(vid, vl);

            vfloat32m8_t va = __riscv_vfmacc_vv_f32m8(vb, vc, vi, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            ptr_c += vl;
            base  += vl;
            avl   -= vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        uint32_t base = 0;

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);

            vuint32m8_t vid = __riscv_vid_v_u32m8(vl);
            vid = __riscv_vadd_vx_u32m8(vid, base + 1, vl);
            vid = __riscv_vsll_vx_u32m8(vid, 1, vl);
            vfloat32m8_t vs = __riscv_vfcvt_f_xu_v_f32m8(vid, vl);

            vfloat32m8_t va = __riscv_vfmul_vv_f32m8(vs, vb, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            base  += vl;
            avl   -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: induction-variable substitution -- replace the s+=2 induction with its closed form 2*(i+1). clang auto-recognizes the FP induction via scalar-evolution (base is distance-0), so this is a NO-OP for clang; kept for a weaker compiler lacking FP SCEV. TYPE-GENERIC: int 2*(i+1) (exact for LEN_1D) cast to real_t -- avoids the double-literal arithmetic that a `2.0*` form would force. */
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

    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        size_t avl    = LEN_1D;
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];
        real_t *ptr_d = &d[0];
        real_t *ptr_e = &e[0];
        real_t *ptr_x = &x[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(ptr_d, vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(ptr_e, vl);

            vfloat32m8_t vx = __riscv_vfmacc_vv_f32m8(vb, vd, vd, vl);
            __riscv_vse32_v_f32m8(ptr_x, vx, vl);

            vfloat32m8_t new_vb = __riscv_vfmacc_vv_f32m8(vc, vd, ve, vl);
            __riscv_vse32_v_f32m8(ptr_b, new_vb, vl);

            ptr_b += vl;
            ptr_c += vl;
            ptr_d += vl;
            ptr_e += vl;
            ptr_x += vl;
            avl   -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        vfloat32m4_t avec, bvec, cvec, dvec, temp;
        vbool8_t mask, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl) {
            vl = __riscv_vsetvl_e32m4(n);
            avec = __riscv_vle32_v_f32m4(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m4(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m4(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m4(ptr_d, vl);
            mask = __riscv_vmflt_vf_f32m4_b8(dvec, 0, vl);
            mask2 = __riscv_vmsbf_m_b8(mask, vl);
            temp = __riscv_vfmacc_vv_f32m4(avec, bvec, cvec, vl);
            __riscv_vse32_v_f32m4_m(mask2, ptr_a, temp, vl);
            if (__riscv_vcpop_m_b8(mask, vl)) {
                exit (0);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: exit-conversion (#12) -- hoist the abort scan (find-first d[i]<0 stays scalar: search idiom); bulk update bounded by the fault index, then exit */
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
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        vfloat32m8_t avec, bvec, cvec, temp;
        vbool4_t mask;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            mask = __riscv_vmfgt_vv_f32m8_b4(cvec, bvec, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);
            if (__riscv_vcpop_m_b4(mask, vl)) {
                mask = __riscv_vmsif_m_b4(mask, vl);
                __riscv_vse32_v_f32m8_m(mask, ptr_a, temp, vl);
                break;
            }
            __riscv_vse32_v_f32m8(ptr_a, temp, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: exit-conversion (#12) -- find-first break index (scalar search), then bulk saxpy up to AND INCLUDING the break iteration */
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

    for(int nl=0;nl<iterations;nl++){
        int i = 0;
        while(i<LEN_1D){
            size_t vl = __riscv_vsetvl_e32m8((size_t)(LEN_1D - i));

            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);

            vuint32m8_t ip_vec = __riscv_vle32_v_u32m8((const uint32_t*)&ip[i], vl);
            vuint32m8_t off = __riscv_vsll_vx_u32m8(ip_vec, 2, vl);

            vfloat32m8_t result = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);

            __riscv_vsuxei32_v_f32m8(&a[0], off, result, vl);

            i += vl;
        }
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
        size_t i = 0;
        while(i < LEN_1D){
            size_t vl = __riscv_vsetvl_e32m8(LEN_1D - i);

            vuint32m8_t vidx = __riscv_vle32_v_u32m8((const uint32_t*)&ip[i], vl);

            vidx = __riscv_vsll_vx_u32m8(vidx, 2, vl);

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);

            vfloat32m8_t vb = __riscv_vluxei32_v_f32m8((const float*)b, vidx, vl);

            va = __riscv_vfmacc_vf_f32m8(va, s, vb, vl);

            __riscv_vse32_v_f32m8(&a[i], va, vl);

            i += vl;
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
        size_t i = 0;
        while(i < LEN_1D){
            size_t vl = __riscv_vsetvl_e32m8((size_t)(LEN_1D - i));

            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);

            vuint32m8_t vidx = __riscv_vle32_v_u32m8((const uint32_t*)&ip[i], vl);
            vidx = __riscv_vsll_vx_u32m8(vidx, 2, vl);

            vfloat32m8_t vb = __riscv_vluxei32_v_f32m8((const float*)b, vidx, vl);
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vc, vl);

            __riscv_vsuxei32_v_f32m8(&a[0], vidx, va, vl);

            i += vl;        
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

    int k;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t i = n1-1;
        while(i < LEN_1D){
            size_t vl = __riscv_vsetvl_e32m8((size_t)(LEN_1D - i));

            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);

            vuint32m8_t vidx = __riscv_vle32_v_u32m8((const uint32_t*)&ip[i], vl);

            vidx = __riscv_vrsub_vx_u32m8(vidx, LEN_1D, vl);
            vidx = __riscv_vsub_vx_u32m8(vidx, 1, vl); 
            vidx = __riscv_vsll_vx_u32m8(vidx, 2, vl); 
            
            vfloat32m8_t vc = __riscv_vluxei32_v_f32m8(&c[0], vidx, vl);

            vfloat32m8_t va = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);

            __riscv_vse32_v_f32m8(&a[i], va, vl);

            i+=vl;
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
        size_t i = 0;
        size_t vlmax = __riscv_vsetvl_e32m8(LEN_1D);
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        while (i < LEN_1D) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(LEN_1D - i));

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);

            vuint32m8_t vidx = __riscv_vle32_v_u32m8((const uint32_t*)&ip[i], vl);
            vidx = __riscv_vsll_vx_u32m8(vidx, 2, vl);

            vfloat32m8_t vb = __riscv_vluxei32_v_f32m8(&b[0], vidx, vl);

            vsum = __riscv_vfmacc_vv_f32m8(vsum, va, vb, vl);

            i += vl;
        }
        vfloat32m1_t vinit = __riscv_vfmv_s_f_f32m1(0.0f, 1);
        vfloat32m1_t vres = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vinit, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(vres);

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
        size_t i = 0;
        size_t vlmax = __riscv_vsetvl_e32m8(LEN_2D-1);
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        while(i<LEN_2D-1) {
            size_t vl = __riscv_vsetvl_e32m8(LEN_2D-1-i);

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[inc+i], vl);

            vuint32m8_t vidx = __riscv_vle32_v_u32m8((const uint32_t*)&ip[i], vl);
            vidx = __riscv_vsll_vx_u32m8(vidx, 2, vl);

            vfloat32m8_t vrow = __riscv_vluxei32_v_f32m8(row, vidx, vl);

            vsum = __riscv_vfmacc_vv_f32m8(vsum, va, vrow, vl);

            i += vl;
        }
        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vres  = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vinit, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(vres);
        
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
        size_t i = 0;
        while(i<LEN_1D) {
            size_t vl = __riscv_vsetvl_e32m8(LEN_1D - i);

            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);

            vuint32m8_t vid = __riscv_vid_v_u32m8(vl);
            vid = __riscv_vadd_vx_u32m8(vid, i, vl);
            vid = __riscv_vsrl_vx_u32m8(vid, 1, vl);
            vid = __riscv_vsll_vx_u32m8(vid, 2, vl); 

            vfloat32m8_t vc = __riscv_vluxei32_v_f32m8(&c[0], vid, vl);

            vfloat32m8_t res = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);

            __riscv_vse32_v_f32m8(&a[i], res, vl);

            i += vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);
            va = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            ptr_c += vl;
            avl   -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else  /* staged scalar source */
#if TRANSFORM_STAGE >= 1  /* stage 1: inlined */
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            __riscv_vse32_v_f32m8(ptr_a, vb, vl);

            ptr_a += vl;
            ptr_b += vl;
            avl   -= vl;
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
        size_t avl      = LEN_1D;
        real_t *ptr_a   = &a[0];
        int    *ptr_ip  = &ip[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vuint32m8_t vindex = __riscv_vle32_v_u32m8((uint32_t *)ptr_ip, vl);
            vindex = __riscv_vsll_vx_u32m8(vindex, 2, vl);
            vfloat32m8_t vb = __riscv_vloxei32_v_f32m8(b, vindex, vl);
            __riscv_vse32_v_f32m8(ptr_a, vb, vl);

            ptr_a  += vl;
            ptr_ip += vl;
            avl    -= vl;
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
        size_t avl     = LEN_1D;
        real_t *ptr_b  = &b[0];
        int    *ptr_ip = &ip[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb    = __riscv_vle32_v_f32m8(ptr_b, vl);
            vuint32m8_t vindex = __riscv_vle32_v_u32m8((uint32_t *)ptr_ip, vl);
            vindex = __riscv_vsll_vx_u32m8(vindex, 2, vl);
            __riscv_vsoxei32_v_f32m8(a, vindex, vb, vl);

            ptr_b  += vl;
            ptr_ip += vl;
            avl    -= vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb   = __riscv_vle32_v_f32m8(ptr_b, vl);
            vbool4_t     mask = __riscv_vmfgt_vf_f32m8_b4(vb, 0.0f, vl);
            __riscv_vse32_v_f32m8_m(mask, ptr_a, vb, vl);

            ptr_a += vl;
            ptr_b += vl;
            avl   -= vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            va = __riscv_vfadd_vv_f32m8(va, vb, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            avl   -= vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            va = __riscv_vfmul_vv_f32m8(va, vb, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            avl   -= vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);
            va = __riscv_vfmacc_vv_f32m8(va, vb, vc, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            ptr_c += vl;
            avl   -= vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            va = __riscv_vfmacc_vf_f32m8(va, s, vb, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            avl   -= vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);
            va = __riscv_vfadd_vv_f32m8(va, __riscv_vfadd_vv_f32m8(vb, vc, vl), vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            ptr_c += vl;
            avl   -= vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);
            va = __riscv_vfmul_vv_f32m8(__riscv_vfmul_vv_f32m8(va, vb, vl), vc, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            ptr_c += vl;
            avl   -= vl;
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, __riscv_vsetvlmax_e32m8());

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vsum = __riscv_vfadd_vv_f32m8(vsum, va, vl);
            ptr_a += vl;
            avl   -= vl;
        }
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vres  = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, __riscv_vsetvlmax_e32m8());
        sum = __riscv_vfmv_f_s_f32m1_f32(vres);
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
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, __riscv_vsetvlmax_e32m8());

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vsum = __riscv_vfmacc_vv_f32m8(vsum, va, vb, vl);
            ptr_a += vl;
            ptr_b += vl;
            avl   -= vl;
        }
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vres  = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, __riscv_vsetvlmax_e32m8());
        dot = __riscv_vfmv_f_s_f32m1_f32(vres);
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

    initialise_arrays("vbor");
    BENCH_START(func_args);
#ifndef STAGED  /* intrinsic reference */
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        size_t avl      = LEN_2D;
        real_t *ptr_a   = &a[0];
        real_t *ptr_b   = &b[0];
        real_t *ptr_c   = &c[0];
        real_t *ptr_d   = &d[0];
        real_t *ptr_e   = &e[0];
        real_t *ptr_f   = &aa[0][0];
        real_t *ptr_x   = &x[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m2(avl);

            vfloat32m2_t va1 = __riscv_vle32_v_f32m2(ptr_a, vl);
            vfloat32m2_t vb1 = __riscv_vle32_v_f32m2(ptr_b, vl);
            vfloat32m2_t vc1 = __riscv_vle32_v_f32m2(ptr_c, vl);
            vfloat32m2_t vd1 = __riscv_vle32_v_f32m2(ptr_d, vl);
            vfloat32m2_t ve1 = __riscv_vle32_v_f32m2(ptr_e, vl);
            vfloat32m2_t vf1 = __riscv_vle32_v_f32m2(ptr_f, vl);

            /* factored, but on independent chains for ILP (op-count parity with autovec but a
               much shorter critical path -- serializing this hurt the board):
               S2(d,e,f)=de+df+ef ; sum_c=c*(d+e+f) ; sum_b=b*(c+d+e+f), so each S2 nests. */
            vfloat32m2_t ef_s = __riscv_vfadd_vv_f32m2(ve1, vf1, vl);            /* e+f              */
            vfloat32m2_t ef   = __riscv_vfmul_vv_f32m2(ve1, vf1, vl);            /* e*f              */
            vfloat32m2_t sdef = __riscv_vfmacc_vv_f32m2(ef, vd1, ef_s, vl);      /* ef + d*(e+f)     */
            vfloat32m2_t t3   = __riscv_vfadd_vv_f32m2(vd1, ef_s, vl);           /* d+e+f            */
            vfloat32m2_t t4   = __riscv_vfadd_vv_f32m2(vc1, t3, vl);             /* c+d+e+f          */
            vfloat32m2_t scdef  = __riscv_vfmacc_vv_f32m2(sdef, vc1, t3, vl);    /* sdef + c*(d+e+f) */
            vfloat32m2_t sbcdef = __riscv_vfmacc_vv_f32m2(scdef, vb1, t4, vl);   /* scdef+ b*(c..f)  */

            vfloat32m2_t na1 = __riscv_vfmul_vv_f32m2(va1, sbcdef, vl);
            vfloat32m2_t nb1 = __riscv_vfmul_vv_f32m2(vb1, scdef, vl);
            vfloat32m2_t nc1 = __riscv_vfmul_vv_f32m2(vc1, sdef, vl);
            vfloat32m2_t nd1 = __riscv_vfmul_vv_f32m2(vd1, ef, vl);

            vfloat32m2_t vab = __riscv_vfmul_vv_f32m2(na1, nb1, vl);
            vfloat32m2_t vcd = __riscv_vfmul_vv_f32m2(nc1, nd1, vl);
            vfloat32m2_t vx  = __riscv_vfmul_vv_f32m2(vab, vcd, vl);             /* (a*b)*(c*d) tree */
            __riscv_vse32_v_f32m2(ptr_x, vx, vl);

            ptr_a += vl; ptr_b += vl; ptr_c += vl;
            ptr_d += vl; ptr_e += vl; ptr_f += vl;
            ptr_x += vl;
            avl   -= vl;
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
