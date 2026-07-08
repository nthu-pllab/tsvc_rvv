#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stddef.h>
#include "common.h"
#include "array_defs.h"

#ifdef __riscv_vector
#include <riscv_vector.h>
#endif

/* interprocedural helpers used by LADDER (original) rungs; defined in tsvc.c */
void s151s(real_t a[LEN_1D], real_t b[LEN_1D], int m);
void s152s(real_t a[LEN_1D], real_t b[LEN_1D], real_t c[LEN_1D], int i);
int s471s(void);
real_t test(real_t* A);
real_t f(real_t a, real_t b);

/* ============================================================================
 * Unified tuned source with a transform LADDER (conditional compilation).
 * Each sNNN_tuned encodes the loop's LVP path as rungs:
 *   default (no flag)          -> RVV-intrinsic realization = the benchmark.
 *   -DLADDER [-DXFORM_STAGE=k]  -> scalar transform ladder:
 *        stage 0 = original loop; stages 1..k = successive scalar transforms.
 *        '>=' caps each loop at its deepest scalar rung; the intrinsic is NEVER
 *        selected under LADDER, so a scalar sweep stays pure compiler auto-vec.
 * Read a function top-down = the LVP: capability (intrinsic) first, then the
 * scalar rungs down to the original. For a transform-gap loop the top scalar rung
 * auto-vectorizes; for a capability-gap loop it stays scalar (only the intrinsic
 * realizes the idiom) -- that transform/capability boundary is visible in-source.
 * ============================================================================ */

real_t s000_tuned(struct args_t *func_args)
{

//    linear dependence testing / no dependence
//    LVP: vectorize   (trivial; no transform -- ladder has only stage 0)

    initialise_arrays("s000");
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
#ifndef LADDER
        /* --- capability rung: RVV intrinsic (default / benchmark) --- */
        int i = 0;
        int n = LEN_1D;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t va = __riscv_vfadd_vf_f32m8(vb, 1.0f, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
            i += vl;
        }
#else
        /* --- ladder: directly vectorizable, no transform (XFORM_STAGE irrelevant) --- */
        for (int i = 0; i < LEN_1D; i++) a[i] = b[i] + 1;
#endif
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum("s000");

}

real_t s111_tuned(struct args_t * func_args)
{
    initialise_arrays("s111");
    BENCH_START(func_args);
#ifndef LADDER
//    linear dependence testing
//    no dependence - vectorizable


    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        // stride of 2
        size_t avl = LEN_1D / 2;
        real_t *ptr_a_even = &a[0];
        real_t *ptr_a_odd = &a[1];
        real_t *ptr_b_odd = &b[1];
        const ptrdiff_t stride = (ptrdiff_t)(2 * sizeof(real_t)); // stride of 2 in bytes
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
#else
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

real_t s1111_tuned(struct args_t * func_args)
{
    initialise_arrays("s1111");
    BENCH_START(func_args);
#ifndef LADDER
//    no dependence - vectorizable
//    jump in data access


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
            
            __riscv_vsse32_v_f32m8(ptr_a_even, stride_a, va, vl); // strided store for even indices of a
            ptr_a_even += vl*2;
            ptr_b += vl;
            ptr_c += vl;
            ptr_d += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s112_tuned(struct args_t * func_args)
{
    initialise_arrays("s112");
    BENCH_START(func_args);
#ifndef LADDER
//    linear dependence testing
//    loop reversal


    for (int nl = 0; nl < BENCH_ITERS(3, 1); nl++) {
        size_t avl = LEN_1D - 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            size_t base = avl - vl;

            //real_t *ptr_a_old = &a[base];
            //real_t *ptr_b = &b[base];
            //real_t *ptr_a_new = &a[base + 1];
            vfloat32m8_t va_old = __riscv_vle32_v_f32m8(&a[base], vl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);
            vfloat32m8_t va_new = __riscv_vfadd_vv_f32m8(va_old, vb, vl);
            __riscv_vse32_v_f32m8(&a[base + 1], va_new, vl);

            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s1112_tuned(struct args_t * func_args)
{
    initialise_arrays("s1112");
    BENCH_START(func_args);
#ifndef LADDER
//    linear dependence testing
//    loop reversal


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
#else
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

real_t s113_tuned(struct args_t * func_args)
{
    initialise_arrays("s113");
    BENCH_START(func_args);
#ifndef LADDER
//    linear dependence testing
//    a(i)=a(1) but no actual dependence cycle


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
#else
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

real_t s1113_tuned(struct args_t * func_args)
{
    initialise_arrays("s1113");
    BENCH_START(func_args);
#ifndef LADDER
//    linear dependence testing
//    one iteration dependency on a(LEN_1D/2) but still vectorizable


    for (int nl = 0; nl < 2*iterations; nl++) {
        size_t mid_point = LEN_1D/2;

        // Loop 1: [0, mid_point]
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

        // Loop 2: [mid_point+1, LEN_1D)
        val = a[mid_point]; // updated value
        avl = LEN_1D - (mid_point + 1);
        //ptr_a = a + mid_point + 1; // already
        //ptr_b = b + mid_point + 1; // already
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
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < 2*iterations; nl++) {
        {   /* split at the single-point dep a[N/2]: iters up to N/2 read OLD a[N/2], after read NEW */
            real_t amid = a[LEN_1D/2];
            for (int i = 0; i <= LEN_1D/2; i++) a[i] = amid + b[i];
            amid = a[LEN_1D/2];
            for (int i = LEN_1D/2+1; i < LEN_1D; i++) a[i] = amid + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < 2*iterations; nl++) {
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

real_t s114_tuned(struct args_t * func_args)
{
    initialise_arrays("s114");
    BENCH_START(func_args);
#ifndef LADDER
//    linear dependence testing
//    transpose vectorization
//    Jump in data access - not vectorizable


    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        // Strided version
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
#else
    /* intrinsic uses strided vlse for the transpose read aa[j][i] */
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < i; j++) {
                aa[i][j] = aa[j][i] + bb[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s114");
}

// %1.1

real_t s115_tuned(struct args_t * func_args)
{
    initialise_arrays("s115");
    BENCH_START(func_args);
#ifndef LADDER
//    linear dependence testing
//    triangular saxpy loop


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
                va = __riscv_vfmacc_vf_f32m8(va, scalar_neg_a_j, vaa, vl); // va = va - aa[j][i] * a[j]
                __riscv_vse32_v_f32m8(ptr_a, va, vl);

                ptr_a += vl;
                ptr_aa += vl;
                avl -= vl;
            }
        }
        
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s1115_tuned(struct args_t * func_args)
{
    initialise_arrays("s1115");
    BENCH_START(func_args);
#ifndef LADDER
//    linear dependence testing
//    triangular saxpy loop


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
                vaa = __riscv_vfmacc_vv_f32m8(vbb, vcc, vaa, vl); // vaa = vbb = vcc*vaa + vbb
                __riscv_vse32_v_f32m8(ptr_aa, vaa, vl);

                ptr_aa += vl;
                ptr_bb += vl;
                ptr_cc += vl * LEN_2D;
                avl -= vl;
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s116_tuned(struct args_t * func_args)
{
    initialise_arrays("s116");
    BENCH_START(func_args);
#ifndef LADDER
//    linear dependence testing


    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        // in the scalar version, last i is eqaul to 31990, and the last element updated is a[31994]=a[LEN_1D-6]
        size_t avl = ((LEN_1D - 5 + 4) / 5) * 5; // round down to nearest multiple of 5
        real_t* ptr_a = a;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t va_shift1 = __riscv_vle32_v_f32m8(ptr_a + 1, vl);
            va = __riscv_vfmul_vv_f32m8(va_shift1, va, vl); // a[i] = a[i+1] * a[i]
            __riscv_vse32_v_f32m8(ptr_a, va, vl);
            ptr_a += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_1D - 1; i++) {   /* reroll: 5x-unrolled -> full stride-1 loop */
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

real_t s118_tuned(struct args_t * func_args)
{
    initialise_arrays("s118");
    BENCH_START(func_args);
#ifndef LADDER
//    linear dependence testing
//    potential dot product recursion


    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            size_t avl = (size_t)i;
            real_t *ptr_a_reversed = &a[i-1];
            real_t *ptr_bb_col = &bb[0][i];
            const ptrdiff_t stride_a_reversed = -(ptrdiff_t)sizeof(real_t); // reverse direction
            const ptrdiff_t stride_bb_col = (ptrdiff_t)(LEN_2D*sizeof(real_t)); // column access in bb
            /*
            Accumulate from a[i] and do redused sum in each step to avoid precision issue.
            Faster but less accurate version: only accumulate in vector register and do reduced sum at the end.
            */
            //vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, __riscv_vsetvlmax_e32m8()); // reduction seed, accumulator
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(a[i], 1); // seed with current a[i]
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t vbb_col = __riscv_vlse32_v_f32m8(ptr_bb_col, stride_bb_col, vl);
                vfloat32m8_t va_reversed = __riscv_vlse32_v_f32m8(ptr_a_reversed, stride_a_reversed, vl);
                
                //vacc = __riscv_vfmacc_vv_f32m8(vacc, vbb_col, va_reversed, vl);
                vfloat32m8_t vprod = __riscv_vfmul_vv_f32m8(vbb_col, va_reversed, vl);
                vacc = __riscv_vfredusum_vs_f32m8_f32m1(vprod, vacc, vl);// use vfredosum for more accuracy
                
                ptr_a_reversed -= vl;
                ptr_bb_col += vl * LEN_2D;
                avl -= vl;
            }
            //vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            //vfloat32m1_t v_res = __riscv_vfredusum_vs_f32m8_f32m1(vacc, vzero, __riscv_vsetvlmax_e32m8());
            //a[i] += __riscv_vfmv_f_s_f32m1_f32(v_res);
            a[i] = __riscv_vfmv_f_s_f32m1_f32(vacc);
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
    BENCH_STOP(func_args);
    return calc_checksum("s118");
}

// %1.1

real_t s119_tuned(struct args_t * func_args)
{
    initialise_arrays("s119");
    BENCH_START(func_args);
#ifndef LADDER
//    linear dependence testing
//    no dependence - vectorizable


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
#else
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

real_t s1119_tuned(struct args_t * func_args)
{
    initialise_arrays("s1119");
    BENCH_START(func_args);
#ifndef LADDER
//    linear dependence testing
//    no dependence - vectorizable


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
#else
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

real_t s121_tuned(struct args_t * func_args)
{
    initialise_arrays("s121");
    BENCH_START(func_args);
#ifndef LADDER
//    induction variable recognition
//    loop with possible ambiguity because of scalar store


    for (int nl = 0; nl < 3*iterations; nl++) {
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
#else
    int j;
    for (int nl = 0; nl < 3*iterations; nl++) {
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

real_t s122_tuned(struct args_t * func_args)
{
    initialise_arrays("s122");
    BENCH_START(func_args);
#ifndef LADDER
//    induction variable recognition
//    variable lower and upper bound, and stride
//    reverse data access and jump in data access
//    with n1=1,n3=1: a[i] += b[LEN_1D-1-i] (reverse read)

    struct{int a;int b;} * x = func_args->arg_info;
    int n1 = x->a;
    int n3 = x->b;


    ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(real_t);
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl    = (LEN_1D - (n1 - 1) + n3 - 1) / n3;
        real_t *ptr_a = &a[n1 - 1];
        real_t *ptr_b = &b[LEN_1D - 1];

        if (n3 == 1) {
            // Unit-stride on a, reverse-stride on b
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);

                vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
                vfloat32m8_t vb = __riscv_vlse32_v_f32m8(ptr_b, neg_stride, vl);
                va = __riscv_vfadd_vv_f32m8(va, vb, vl);
                __riscv_vse32_v_f32m8(ptr_a, va, vl);

                ptr_a += vl;
                ptr_b -= vl;
                avl -= vl;
            }
        } else {
            // General case: strided access on both a and b
            ptrdiff_t a_stride = n3 * sizeof(real_t);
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
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
#if XFORM_STAGE >= 1
    struct{int a;int b;} * x = func_args->arg_info;
    int n1 = x->a;
    int n3 = x->b;


    int j, k;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        j = 1;
        k = 0;
        /* versioning: TSVC runs n3==1 -> reverse unit-stride, vectorizes (strided only needed for n3!=1, never run) */
        if (n3 == 1) { for (int i = n1-1; i < LEN_1D; i++)     { k += j; a[i] += b[LEN_1D - k]; } }
        else         { for (int i = n1-1; i < LEN_1D; i += n3) { k += j; a[i] += b[LEN_1D - k]; } }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s122");
}

// %1.2

real_t s123_tuned(struct args_t * func_args)
{
    initialise_arrays("s123");
    BENCH_START(func_args);
#ifndef LADDER
//    induction variable recognition
//    induction variable under an if
//    vectorized using viota.m + vcpop.m + indexed scatter


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl    = LEN_1D / 2;
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];
        real_t *ptr_d = &d[0];
        real_t *ptr_e = &e[0];
        uint32_t j_base = 0;

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(ptr_d, vl);
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(ptr_e, vl);

            // t = d[i] * e[i]
            vfloat32m8_t vt = __riscv_vfmul_vv_f32m8(vd, ve, vl);
            // bVal = b[i] + t, cVal = c[i] + t
            vfloat32m8_t vbval = __riscv_vfadd_vv_f32m8(vb, vt, vl);
            vfloat32m8_t vcval = __riscv_vfadd_vv_f32m8(vc, vt, vl);

            // mask: c[i] > 0
            vbool4_t mask = __riscv_vmfgt_vf_f32m8_b4(vc, 0.f, vl);

            // viota.m: exclusive prefix popcount of mask
            vuint32m8_t vio = __riscv_viota_m_u32m8(mask, vl);
            // vid: lane indices
            vuint32m8_t vid = __riscv_vid_v_u32m8(vl);

            // idx_b = (j_base + vid + vio) * sizeof(real_t)
            vuint32m8_t vidx = __riscv_vadd_vv_u32m8(vid, vio, vl);
            vidx = __riscv_vadd_vx_u32m8(vidx, j_base, vl);
            vuint32m8_t vidx_bytes = __riscv_vsll_vx_u32m8(vidx, 2, vl);

            // scatter store bVal to a[j_base + vid + vio]
            __riscv_vsoxei32_v_f32m8(a, vidx_bytes, vbval, vl);

            // idx_c = idx_b + 1 (byte offset + 4)
            vuint32m8_t vidx_c_bytes = __riscv_vadd_vx_u32m8(vidx_bytes, 4, vl);

            // masked scatter store cVal to a[j_base + vid + vio + 1]
            __riscv_vsoxei32_v_f32m8_m(mask, a, vidx_c_bytes, vcval, vl);

            // advance j_base: each lane contributes 1, plus extra for mask hits
            unsigned long extra = __riscv_vcpop_m_b4(mask, vl);
            j_base += vl + extra;

            ptr_b += vl; ptr_c += vl; ptr_d += vl; ptr_e += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s124_tuned(struct args_t * func_args)
{
    initialise_arrays("s124");
    BENCH_START(func_args);
#ifndef LADDER
//    induction variable recognition
//    induction variable under both sides of if (same value)


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl    = LEN_1D;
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

            // select b[i] or c[i] based on b[i] > 0
            vbool4_t mask = __riscv_vmfgt_vf_f32m8_b4(vb, 0.f, vl);
            vfloat32m8_t vsel = __riscv_vmerge_vvm_f32m8(vc, vb, mask, vl);

            // a[i] = sel + d[i] * e[i]
            vfloat32m8_t va = __riscv_vfmacc_vv_f32m8(vsel, vd, ve, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl; ptr_b += vl; ptr_c += vl;
            ptr_d += vl; ptr_e += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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
real_t s125_tuned(struct args_t * func_args)
{
    initialise_arrays("s125");
    BENCH_START(func_args);
#ifndef LADDER
//    induction variable recognition
//    induction variable in two loops; collapsing possible
//    loop collapsing: k = i*LEN_2D + j, flat iteration over LEN_2D*LEN_2D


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
#else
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
real_t s126_tuned(struct args_t * func_args)
{
    initialise_arrays("s126");
    BENCH_START(func_args);
#ifndef LADDER
//    induction variable recognition
//    induction variable in two loops; recurrence in inner loop
//    loop interchange: vectorize along i, iterate j as outer


    ptrdiff_t flat_stride = LEN_2D * sizeof(real_t);
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        // Loop interchange: j-outer, i-inner
        // Original k-1 = i*LEN_2D + (j-1) for each (i, j)
        for (int j = 1; j < LEN_2D; j++) {
            size_t avl = LEN_2D;
            real_t *ptr_bb_prev = &bb[j-1][0];
            real_t *ptr_bb_cur  = &bb[j][0];
            real_t *ptr_cc      = &cc[j][0];
            // flat_2d_array[i*LEN_2D + (j-1)]: stride LEN_2D along i
            real_t *ptr_flat    = &flat_2d_array[j-1];

            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);

                vfloat32m8_t vbb_prev = __riscv_vle32_v_f32m8(ptr_bb_prev, vl);
                vfloat32m8_t vcc      = __riscv_vle32_v_f32m8(ptr_cc, vl);
                vfloat32m8_t vflat    = __riscv_vlse32_v_f32m8(ptr_flat, flat_stride, vl);

                // bb[j][i] = bb[j-1][i] + flat[i*LEN_2D+j-1] * cc[j][i]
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
#else
#if XFORM_STAGE >= 2
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        /* stage 2: + interchange (j outer) */
        for (int j = 1; j < LEN_2D; j++)
            for (int i = 0; i < LEN_2D; i++)
                bb[j][i] = bb[j-1][i] + flat_2d_array[i*LEN_2D + j-1] * cc[j][i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif XFORM_STAGE >= 1
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        /* stage 1: induction_substitution only (k-1 = i*LEN_2D + j-1) */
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

real_t s127_tuned(struct args_t * func_args)
{
    initialise_arrays("s127");
    BENCH_START(func_args);
#ifndef LADDER
//    induction variable recognition
//    induction variable with multiple increments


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

            // a[2*i] = b[i] + c[i] * d[i]
            vfloat32m8_t va0 = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);
            __riscv_vsse32_v_f32m8(ptr_a, stride, va0, vl);

            // a[2*i+1] = b[i] + d[i] * e[i]
            vfloat32m8_t va1 = __riscv_vfmacc_vv_f32m8(vb, vd, ve, vl);
            __riscv_vsse32_v_f32m8(ptr_a + 1, stride, va1, vl);

            ptr_a += vl * 2;
            ptr_b += vl; ptr_c += vl; ptr_d += vl; ptr_e += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s128_tuned(struct args_t * func_args)
{
    initialise_arrays("s128");
    BENCH_START(func_args);
#ifndef LADDER
//    induction variables
//    coupled induction variables
//    jump in data access


    ptrdiff_t stride = 2 * sizeof(real_t);
    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t avl    = LEN_1D / 2;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        real_t *ptr_c = &c[0];
        real_t *ptr_d = &d[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            // a[i] = b[2*i] - d[i]
            vfloat32m8_t vb = __riscv_vlse32_v_f32m8(ptr_b, stride, vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(ptr_d, vl);
            vfloat32m8_t va = __riscv_vfsub_vv_f32m8(vb, vd, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            // b[2*i] = a[i] + c[2*i]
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
#else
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

real_t s131_tuned(struct args_t * func_args)
{
    initialise_arrays("s131");
    BENCH_START(func_args);
#ifndef LADDER
//    global data flow analysis
//    forward substitution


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
#else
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

real_t s132_tuned(struct args_t * func_args)
{
    initialise_arrays("s132");
    BENCH_START(func_args);
#ifndef LADDER
//    global data flow analysis
//    loop with multiple dimension ambiguous subscripts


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
#else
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

real_t s141_tuned(struct args_t * func_args)
{
    initialise_arrays("s141");
    BENCH_START(func_args);
#ifndef LADDER
//    nonlinear dependence testing
//    walk a row in a symmetric packed array
//    element a(i,j) for (int j>i) stored in location j*(j-1)/2+i


    ptrdiff_t bb_col_stride = LEN_2D * sizeof(real_t);
    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            uint32_t k_base = (i+1) * ((i+1) - 1) / 2 + (i+1)-1;
            uint32_t j_start = i;
            size_t avl = LEN_2D - i;
            real_t *ptr_bb = &bb[i][i];

            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m4(avl);

                // Generate k indices: k[n] = k_base + n*(j_start+1) + n*(n-1)/2
                vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
                vuint32m4_t linear = __riscv_vmul_vx_u32m4(vid, j_start + 1, vl);
                vuint32m4_t vid_m1 = __riscv_vsub_vx_u32m4(vid, 1, vl);
                vuint32m4_t tri = __riscv_vmul_vv_u32m4(vid, vid_m1, vl);
                tri = __riscv_vsrl_vx_u32m4(tri, 1, vl);
                vuint32m4_t k_vec = __riscv_vadd_vv_u32m4(linear, tri, vl);
                k_vec = __riscv_vadd_vx_u32m4(k_vec, k_base, vl);
                vuint32m4_t k_bytes = __riscv_vsll_vx_u32m4(k_vec, 2, vl);

                // Strided load bb[j][i] (column access)
                vfloat32m4_t vbb = __riscv_vlse32_v_f32m4(ptr_bb, bb_col_stride, vl);

                // Indexed load flat_2d_array[k], add, store back
                vfloat32m4_t vflat = __riscv_vloxei32_v_f32m4(flat_2d_array, k_bytes, vl);
                vflat = __riscv_vfadd_vv_f32m4(vflat, vbb, vl);
                __riscv_vsoxei32_v_f32m4(flat_2d_array, k_bytes, vflat, vl);

                // Advance: k_base += vl*(j_start+1) + vl*(vl-1)/2
                k_base += vl * (j_start + 1) + vl * (vl - 1) / 2;
                j_start += vl;
                ptr_bb += vl * LEN_2D;
                avl -= vl;
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
#if XFORM_STAGE >= 1
    /* rung 1: loop INTERCHANGE (j outer, i inner). Index k(i,j)=i+j*(j+1)/2 becomes base+i (unit-stride in i)
       and bb[j][i] becomes a row walk (unit-stride) -> compiler auto-vectorizes with plain vle/vse. Valid: all
       k are distinct (packed upper triangle), so reordering the += is exact (each flat[k] touched once). */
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

real_t s151_tuned(struct args_t * func_args)
{
    initialise_arrays("s151");
    BENCH_START(func_args);
#ifndef LADDER
//    interprocedural data flow analysis
//    passing parameter information into a subroutine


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
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) a[i] = a[i+1] + b[i];   /* inline s151s(a,b,1) */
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

real_t s152_tuned(struct args_t * func_args)
{
    initialise_arrays("s152");
    BENCH_START(func_args);
#ifndef LADDER
//    interprocedural data flow analysis
//    collecting information from a subroutine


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
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            b[i] = d[i] * e[i];
            a[i] += b[i] * c[i];              /* inline s152s */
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

real_t s161_tuned(struct args_t * func_args)
{
    initialise_arrays("s161");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    tests for recognition of loop independent dependences
//    between statements in mutually exclusive regions.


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
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        /* distribute: c-writes (else) first — preserves the only cross-iter dep S2(i)->S1(i+1) on c */
        for (int i = 0; i < LEN_1D-1; ++i) if (b[i] <  (real_t)0.) c[i+1] = a[i] + d[i] * d[i];
        for (int i = 0; i < LEN_1D-1; ++i) if (b[i] >= (real_t)0.) a[i]   = c[i] + d[i] * e[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s1161_tuned(struct args_t * func_args)
{
    initialise_arrays("s1161");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    tests for recognition of loop independent dependences
//    between statements in mutually exclusive regions.


    for (int nl = 0; nl < iterations; nl++) {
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
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < iterations; nl++) {
        /* distribute: guards on read-only c; a-writes first, then b reads a on the untouched (c<0) lanes */
        for (int i = 0; i < LEN_1D-1; ++i) if (c[i] >= (real_t)0.) a[i] = c[i] + d[i] * e[i];
        for (int i = 0; i < LEN_1D-1; ++i) if (c[i] <  (real_t)0.) b[i] = a[i] + d[i] * d[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < iterations; nl++) {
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
real_t s162_tuned(struct args_t * func_args)
{
    initialise_arrays("s162");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    deriving assertions

    int k = *(int*)func_args->arg_info;


    for (int nl = 0; nl < iterations; nl++) {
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
#else
    int k = *(int*)func_args->arg_info;


    for (int nl = 0; nl < iterations; nl++) {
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
real_t s171_tuned(struct args_t * func_args)
{
    initialise_arrays("s171");
    BENCH_START(func_args);
#ifndef LADDER
//    symbolics
//    symbolic dependence tests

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
#else
    int inc = *(int*)func_args->arg_info;


    for (int nl = 0; nl < iterations; nl++) {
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
real_t s172_tuned(struct args_t * func_args)
{
    initialise_arrays("s172");
    BENCH_START(func_args);
#ifndef LADDER
//    symbolics
//    vectorizable if n3 .ne. 0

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
#else
#if XFORM_STAGE >= 1
    struct{int a;int b;} * x = func_args->arg_info;
    int n1 = x->a;
    int n3 = x->b;


    for (int nl = 0; nl < iterations; nl++) {
        /* versioning: n3==1 -> unit-stride a[i]+=b[i], vectorizes */
        if (n3 == 1) for (int i = n1-1; i < LEN_1D; i++)     a[i] += b[i];
        else         for (int i = n1-1; i < LEN_1D; i += n3) a[i] += b[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    struct{int a;int b;} * x = func_args->arg_info;
    int n1 = x->a;
    int n3 = x->b;


    for (int nl = 0; nl < iterations; nl++) {
        for (int i = n1-1; i < LEN_1D; i += n3) {
            a[i] += b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s172");
}

// %1.7

real_t s173_tuned(struct args_t * func_args)
{
    initialise_arrays("s173");
    BENCH_START(func_args);
#ifndef LADDER
//    symbolics
//    expression in loop bounds and subscripts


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
#else
    int k = LEN_1D/2;
    for (int nl = 0; nl < 10*iterations; nl++) {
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
real_t s174_tuned(struct args_t * func_args)
{
    initialise_arrays("s174");
    BENCH_START(func_args);
#ifndef LADDER
//    symbolics
//    loop with subscript that may seem ambiguous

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
#else
    int M = *(int*)func_args->arg_info;


    for (int nl = 0; nl < 10*iterations; nl++) {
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
real_t s175_tuned(struct args_t * func_args)
{
    initialise_arrays("s175");
    BENCH_START(func_args);
#ifndef LADDER
//    symbolics
//    symbolic dependence tests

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
#else
#if XFORM_STAGE >= 1
    int inc = *(int*)func_args->arg_info;


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        /* versioning: inc==1 -> single-stmt read-ahead anti (inherently vectorizable) */
        if (inc == 1) for (int i = 0; i < LEN_1D-1; i++)      a[i] = a[i + 1]   + b[i];
        else          for (int i = 0; i < LEN_1D-1; i += inc) a[i] = a[i + inc] + b[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    int inc = *(int*)func_args->arg_info;


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i += inc) {
            a[i] = a[i + inc] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s175");
}

// %1.7

real_t s176_tuned(struct args_t * func_args)
{
    initialise_arrays("s176");
    BENCH_START(func_args);
#ifndef LADDER
//    symbolics
//    convolution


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
#else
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

real_t s211_tuned(struct args_t * func_args)
{
    initialise_arrays("s211");
    BENCH_START(func_args);
#ifndef LADDER
//    statement reordering
//    statement reordering allows vectorization


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        // Reorder: compute b[i] first, then a[i] reads updated b[i-1]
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

            // b[i] = b[i+1] - e[i] * d[i]
            vfloat32m8_t vbp = __riscv_vle32_v_f32m8(ptr_bp, vl);
            vfloat32m8_t vd  = __riscv_vle32_v_f32m8(ptr_d, vl);
            vfloat32m8_t ve  = __riscv_vle32_v_f32m8(ptr_e, vl);
            vfloat32m8_t vb  = __riscv_vfnmsac_vv_f32m8(vbp, ve, vd, vl);
            __riscv_vse32_v_f32m8(ptr_b, vb, vl);

            // a[i] = b[i-1] + c[i] * d[i]  (b[i-1] now updated)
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
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D-1; i++) {   /* mem_reorder: swap — produce b before a reads b[i-1] */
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

real_t s212_tuned(struct args_t * func_args)
{
    initialise_arrays("s212");
    BENCH_START(func_args);
#ifndef LADDER
//    statement reordering
//    dependency needing temporary


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl = LEN_1D - 1;
        real_t *ptr_a  = &a[0];
        real_t *ptr_a1 = &a[1];
        real_t *ptr_b  = &b[0];
        real_t *ptr_c  = &c[0];
        real_t *ptr_d  = &d[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            // Reorder: compute b[i] first using old a[i+1], then a[i] *= c[i]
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
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {   /* mem_reorder: swap — b reads OLD a[i+1] before a[i] update */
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

real_t s1213_tuned(struct args_t * func_args)
{
    initialise_arrays("s1213");
    BENCH_START(func_args);
#ifndef LADDER
//    statement reordering
//    dependency needing temporary


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        // Reorder: b[i] first using old a[i+1], then a[i] using updated b[i-1]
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
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        /* mem_reorder: SWAP the two statements (S2 before S1) within the one loop — b is produced
           before a consumes b[i-1]; b reads OLD a[i+1]. S1/S2 don't overlap within an iteration, so
           the swap is semantics-preserving. (This is reorder, NOT distribute/fission.) */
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

real_t s221_tuned(struct args_t * func_args)
{
    initialise_arrays("s221");
    BENCH_START(func_args);
#ifndef LADDER
//    loop distribution
//    loop that is partially recursive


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
#else
#if XFORM_STAGE >= 1
    /* distribute: S1 vectorizes; S2 (b-scan) stays scalar */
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

real_t s1221_tuned(struct args_t * func_args)
{
    initialise_arrays("s1221");
    BENCH_START(func_args);
#ifndef LADDER
//    run-time symbolic resolution


    for (int nl = 0; nl < iterations; nl++) {
        size_t n = LEN_1D - 4;
        float *ptr_a = a + 4;
        float *ptr_b = b + 4;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl) {
            size_t limit = (n < 4) ? n : 4;
            vl = __riscv_vsetvl_e32m1(limit);
            vfloat32m1_t avec = __riscv_vle32_v_f32m1(ptr_a, vl);
            vfloat32m1_t bvec = __riscv_vle32_v_f32m1(ptr_b - 4, vl);
            vfloat32m1_t res =  __riscv_vfadd_vv_f32m1(bvec, avec, vl);
            __riscv_vse32_v_f32m1(ptr_b, res, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < iterations; nl++) {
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

real_t s222_tuned(struct args_t * func_args)
{
    initialise_arrays("s222");
    BENCH_START(func_args);
//    loop distribution
//    partial loop vectorization, recurrence in middle (RESTORED original semantics: b[i]=b[i-1]*b[i-1]*a[i])
//    Valid distribution (SCC = {S2}): S1(a+=b*c) vec | S2(b=b[i-1]^2*a) scalar recurrence | S3(a-=b*c) vec.
//    Distribution is EXACT vs the fused loop (S1 reads original b; S2 identical scalar; S3 reads new b).
#ifndef LADDER
    /* oracle: distributed partial vectorization. Loop range i=1..LEN_1D-1 (avl=LEN_1D-1, base index 1).
       S1 (a+=b*c) and S3 (a-=b*c) vectorized via intrinsics; S2 (b=b[i-1]^2*a) is the scalar recurrence. */
    for (int nl = 0; nl < BENCH_ITERS(iterations, 2); nl++) {
        /* S1: a[i] += b[i] * c[i]  (vfmacc) */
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
        /* S2: scalar recurrence */
        for (int i = 1; i < LEN_1D; i++) b[i] = b[i - 1] * b[i - 1] * a[i];
        /* S3: a[i] -= b[i] * c[i]  (vfnmsac: va = va - vb*vc) */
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
#else
#if XFORM_STAGE >= 1
    /* rung 1: loop distribution -> unlocks vectorization of S1 and S3 (S2 stays scalar). */
    for (int nl = 0; nl < BENCH_ITERS(iterations, 2); nl++) {
        for (int i = 1; i < LEN_1D; i++) a[i] += b[i] * c[i];
        for (int i = 1; i < LEN_1D; i++) b[i] = b[i - 1] * b[i - 1] * a[i];
        for (int i = 1; i < LEN_1D; i++) a[i] -= b[i] * c[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    /* rung 0: as-written fused loop */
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

real_t s231_tuned(struct args_t * func_args)
{
    initialise_arrays("s231");
    BENCH_START(func_args);
#ifndef LADDER
//    loop interchange
//    loop with data dependency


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
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {   /* interchange: j-recurrence outer, vectorize the i-loop */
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

real_t s232_tuned(struct args_t * func_args)
{
    initialise_arrays("s232");
    BENCH_START(func_args);
#ifndef LADDER
//    loop interchange
//    interchanging of triangular loops


    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            int j = i;
            int n = LEN_2D - j;

            // generate index [0, 1*stride, 2*stride, ...]
            size_t vlmax = __riscv_vsetvlmax_e32m8();
            uint32_t byte_stride = LEN_2D * sizeof(float);
            vuint32m8_t v_index = __riscv_vid_v_u32m8(vlmax);
            v_index = __riscv_vmul_vx_u32m8(v_index, byte_stride, vlmax);

            float *ptr_aa = &aa[j][i - 1];
            float *ptr_bb = &bb[j][i];
            float *ptr_des = &aa[j][i];
            vfloat32m8_t aavec, bbvec, temp;

            for (size_t vl; n > 0; n -= vl, ptr_aa += vl * LEN_2D, ptr_bb += vl * LEN_2D, ptr_des += vl * LEN_2D) {
                vl = __riscv_vsetvl_e32m8(n);
                aavec = __riscv_vluxei32_v_f32m8(ptr_aa, v_index, vl);
                bbvec = __riscv_vluxei32_v_f32m8(ptr_bb, v_index, vl);
                temp = __riscv_vfmacc_vv_f32m8(bbvec, aavec, aavec, vl);
                __riscv_vsuxei32_v_f32m8(ptr_des, v_index, temp, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {   /* interchange (triangular): i-recurrence outer, vectorize j-loop */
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

real_t s1232_tuned(struct args_t * func_args)
{
    initialise_arrays("s1232");
    BENCH_START(func_args);
#ifndef LADDER
//    loop interchange
//    interchanging of triangular loops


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
#else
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

real_t s233_tuned(struct args_t * func_args)
{
    initialise_arrays("s233");
    BENCH_START(func_args);
#ifndef LADDER
//    loop interchange
//    interchanging with one of two inner loops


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
#else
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
    BENCH_STOP(func_args);
    return calc_checksum("s233");
}

real_t s2233_tuned(struct args_t * func_args)
{
    initialise_arrays("s2233");
    BENCH_START(func_args);
#ifndef LADDER
//    loop interchange
//    interchanging with one of two inner loops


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
#else
#if XFORM_STAGE >= 2
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        /* stage 2: + interchange the aa-nest (j outer) */
        for (int j = 1; j < LEN_2D; j++)
            for (int i = 1; i < LEN_2D; i++)
                aa[j][i] = aa[j-1][i] + cc[j][i];
        for (int i = 1; i < LEN_2D; i++)
            for (int j = 1; j < LEN_2D; j++)
                bb[i][j] = bb[i-1][j] + cc[i][j];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#elif XFORM_STAGE >= 1
    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        /* stage 1: distribute (fission the i-loop) */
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
real_t s235_tuned(struct args_t * func_args)
{

//    loop interchanging / imperfectly nested loops
//    LVP: distribute -> interchange -> vectorize

    initialise_arrays("s235");
    BENCH_START(func_args);

    for (int nl = 0; nl < 200*BENCH_ITERS(1, LEN_2D); nl++) {
#ifndef LADDER
        /* --- capability rung: RVV intrinsic (distribute + interchange, both loops vectorized) --- */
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
#else
  #if XFORM_STAGE >= 2
        /* stage 2 -- distribute + interchange: j-outer / i-inner vectorizes over i (strided) */
        for (int i = 0; i < LEN_2D; i++) a[i] += b[i] * c[i];
        for (int j = 1; j < LEN_2D; j++)
            for (int i = 0; i < LEN_2D; i++)
                aa[j][i] = aa[j-1][i] + bb[j][i] * a[i];
  #elif XFORM_STAGE >= 1
        /* stage 1 -- distribute only: a-update split out, but j-inner recurrence remains -> no vec */
        for (int i = 0; i < LEN_2D; i++) a[i] += b[i] * c[i];
        for (int i = 0; i < LEN_2D; i++)
            for (int j = 1; j < LEN_2D; j++)
                aa[j][i] = aa[j-1][i] + bb[j][i] * a[i];
  #else
        /* stage 0 -- original: imperfectly nested (a-update fused with the j-recurrence) */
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

real_t s241_tuned(struct args_t * func_args)
{

//    node splitting
//    LVP: node_split -> vectorize   (cross-statement backward anti on a[i+1])

    initialise_arrays("s241");
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
#ifndef LADDER
        /* --- capability rung: RVV intrinsic (preload a[i+1] = node_split in a vector reg) --- */
        size_t avl = LEN_1D - 1;
        size_t base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[base], vl);
            vfloat32m8_t va1 = __riscv_vle32_v_f32m8(&a[base+1], vl); // preload a[i+1]
            vfloat32m8_t va = __riscv_vfmul_vv_f32m8(vb, vc, vl);
            va = __riscv_vfmul_vv_f32m8(va, vd, vl);
            __riscv_vse32_v_f32m8(&a[base], va, vl);
            va1 = __riscv_vfmul_vv_f32m8(va, va1, vl); // a[i] * a[i+1]
            vb = __riscv_vfmul_vv_f32m8(va1, vd, vl); // a[i] * a[i+1] * d[i]
            __riscv_vse32_v_f32m8(&b[base], vb, vl);
            base += vl;
            avl -= vl;
        }
#else
  #if XFORM_STAGE >= 1
        /* stage 1 -- node_split: hoist the a[i+1] read ABOVE the a[i] store (lexically-forward anti) */
        for (int i = 0; i < LEN_1D-1; i++) {
            real_t anext = a[i+1];
            a[i] = b[i] * c[i] * d[i];
            b[i] = a[i] * anext * d[i];
        }
  #else
        /* stage 0 -- original: cross-statement backward anti on a[i+1]; LAA refuses to vectorize */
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

//int s242(real_t s1, real_t s2)
real_t s242_tuned(struct args_t * func_args)
{
    initialise_arrays("s242");
    BENCH_START(func_args);
#ifndef LADDER
//    node splitting
//    Mathematically equivalent but different result due to different operation order

    struct{real_t a;real_t b;} * x = func_args->arg_info;
    real_t s1 = x->a;
    real_t s2 = x->b;


    for (int nl = 0; nl < BENCH_ITERS(1,5); nl++) {
        ///*  Version 1: Direct vectorization (checksum mismatch due to different order of operations)
        size_t avl = LEN_1D -1;
        real_t *a_ptr = a + 1;
        real_t *b_ptr = b + 1;
        real_t *c_ptr = c + 1;
        real_t *d_ptr = d + 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            real_t a_prev_scalar = *(a_ptr - 1);                     // a[i-1]
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(b_ptr, vl);      // b[i]
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(c_ptr, vl);      // c[i]
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(d_ptr, vl);      // d[i]
            vfloat32m8_t vs1 = __riscv_vfmv_v_f_f32m8(s1, vl);       // s1
            vfloat32m8_t vs2 = __riscv_vfmv_v_f_f32m8(s2, vl);       // s2

            // compute temp = s1 + s2 + b[i] + c[i] + d[i];
            vfloat32m8_t vtemp = __riscv_vfadd_vv_f32m8(vs1, vs2, vl);
            vtemp = __riscv_vfadd_vv_f32m8(vtemp, vb, vl);
            vtemp = __riscv_vfadd_vv_f32m8(vtemp, vc, vl);
            vtemp = __riscv_vfadd_vv_f32m8(vtemp, vd, vl);
            
            
            // a[i]   = a[i-1] + temp[i]
            // a[i+1] = a[i-1] + temp[i] + temp[i+1]
            // a[i+2] = a[i-1] + temp[i] + temp[i+1] + temp[i+2]
            // ...
            vfloat32m8_t va = __riscv_vfmv_v_f_f32m8(a_prev_scalar, vl); // initialize va with a[i-1]
            // Parallel prefix sum
            vfloat32m8_t vzero = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            for(int shift=1; shift < vl; shift*=2){
                vfloat32m8_t vtemp_shifted = __riscv_vslideup_vx_f32m8(vzero, vtemp, shift, vl);
                vtemp = __riscv_vfadd_vv_f32m8(vtemp, vtemp_shifted, vl);
            }
            va = __riscv_vfadd_vv_f32m8(va, vtemp, vl);

            __riscv_vse32_v_f32m8(a_ptr, va, vl);

            a_ptr += vl;
            b_ptr += vl;
            c_ptr += vl;
            d_ptr += vl;
            avl -= vl;
        }
        //*/

        /* Version 2: Converting s1 + s2 + b[i] + c[i] + d[i] into integer operations (checksum match)
        size_t avl = LEN_1D -1;
        real_t *a_ptr = a + 1;
        real_t *b_ptr = b + 1;
        real_t *c_ptr = c + 1;
        real_t *d_ptr = d + 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            real_t a_prev_scalar = *(a_ptr - 1);                     // a[i-1]
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(b_ptr, vl);      // b[i]
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(c_ptr, vl);      // c[i]
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(d_ptr, vl);      // d[i]
            vfloat32m8_t vs1 = __riscv_vfmv_v_f_f32m8(s1, vl);       // s1
            vfloat32m8_t vs2 = __riscv_vfmv_v_f_f32m8(s2, vl);       // s2

            // compute temp = s1 + s2 + b[i] + c[i] + d[i];
            vfloat32m8_t vtemp = __riscv_vfadd_vv_f32m8(vs1, vs2, vl);
            vtemp = __riscv_vfadd_vv_f32m8(vtemp, vb, vl);
            vtemp = __riscv_vfadd_vv_f32m8(vtemp, vc, vl);
            vtemp = __riscv_vfadd_vv_f32m8(vtemp, vd, vl);
            
            
            // a[i]   = a[i-1] + temp[i]
            // a[i+1] = a[i-1] + temp[i] + temp[i+1]
            // a[i+2] = a[i-1] + temp[i] + temp[i+1] + temp[i+2]
            // ...
            vfloat32m8_t va = __riscv_vfmv_v_f_f32m8(a_prev_scalar, vl); // initialize va with a[i-1]
            // Parallel prefix sum
            vint32m8_t vtemp_int = __riscv_vfcvt_x_f_v_i32m8(vtemp, vl); // convert to int for prefix sum
            vint32m8_t vzero_int = __riscv_vmv_v_x_i32m8(0, vl);
            for(int shift=1; shift < vl; shift*=2){
                vint32m8_t vtemp_int_shifted = __riscv_vslideup_vx_i32m8(vzero_int, vtemp_int, shift, vl);
                vtemp_int = __riscv_vadd_vv_i32m8(vtemp_int, vtemp_int_shifted, vl);
            }
            vtemp = __riscv_vfcvt_f_x_v_f32m8(vtemp_int, vl); // convert back to float
            va = __riscv_vfadd_vv_f32m8(va, vtemp, vl);

            __riscv_vse32_v_f32m8(a_ptr, va, vl);

            a_ptr += vl;
            b_ptr += vl;
            c_ptr += vl;
            d_ptr += vl;
            avl -= vl;
        }
        */
        
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    struct{real_t a;real_t b;} * x = func_args->arg_info;
    real_t s1 = x->a;
    real_t s2 = x->b;


    for (int nl = 0; nl < BENCH_ITERS(1,5); nl++) {
        for (int i = 1; i < LEN_1D; ++i) {
            a[i] = a[i - 1] + s1 + s2 + b[i] + c[i] + d[i];

            // a[i] = s1 + s2 + b[i] + c[i] + d[i] + a[i - 1];
            // or
            // a[i] = a[i - 1] + (s1 + s2 + b[i] + c[i] + d[i]);
            // wcwang: 
            // By this way, checksum of the vectorized version (version 1) can be aligned 
            // with the scalar version without converting part of float operations
            // into integer operations.
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s242");
}

// %2.4

real_t s243_tuned(struct args_t * func_args)
{
    initialise_arrays("s243");
    BENCH_START(func_args);
#ifndef LADDER
//    node splitting
//    false dependence cycle breaking


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl = LEN_1D -1;
        size_t base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);      // b[i]
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);      // c[i]
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[base], vl);      // d[i]
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[base], vl);      // e[i]
            vfloat32m8_t va1 = __riscv_vle32_v_f32m8(&a[base+1], vl);   // a[i+1]

            vfloat32m8_t va = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);  // a[i] = b[i] + c[i] * d[i]
            vb = __riscv_vfmacc_vv_f32m8(va, vd, ve, vl);               // b[i] = a[i] + d[i] * e[i]
            va = __riscv_vfmacc_vv_f32m8(vb, va1, vd, vl);              // a[i] = b[i] + a[i+1] * d[i]
            __riscv_vse32_v_f32m8(&a[base], va, vl);                    // a[i]
            __riscv_vse32_v_f32m8(&b[base], vb, vl);                    // b[i]

            base += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            a[i] = b[i] + c[i  ] * d[i];
            b[i] = a[i] + d[i  ] * e[i];
            a[i] = b[i] + a[i+1] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s243");
}

// %2.4

real_t s244_tuned(struct args_t * func_args)
{
    initialise_arrays("s244");
    BENCH_START(func_args);
#ifndef LADDER
//    node splitting
//    false dependence cycle breaking


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl = LEN_1D - 1;
        size_t base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);      // b[i]
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);      // c[i]
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[base], vl);      // d[i]
            vfloat32m8_t va = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);  // a[i] = b[i] + c[i] * d[i]
            __riscv_vse32_v_f32m8(&a[base], va, vl);
            vb = __riscv_vfadd_vv_f32m8(vc, vb, vl);                    // b[i] = c[i] + b[i]
            __riscv_vse32_v_f32m8(&b[base], vb, vl);

            base += vl;
            avl -= vl;
        }
        a[LEN_1D-1] = b[LEN_1D-2] + a[LEN_1D-1] * d[LEN_1D-2]; // handle last iteration separately
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; ++i) {   /* dead_store_elim: S3's a[i+1] store is overwritten by S1 next iter (dead) */
            a[i] = b[i] + c[i] * d[i];
            b[i] = c[i] + b[i];
        }
        a[LEN_1D-1] = b[LEN_1D-2] + a[LEN_1D-1] * d[LEN_1D-2];  /* the one live S3 (boundary) */
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s1244_tuned(struct args_t * func_args)
{
    initialise_arrays("s1244");
    BENCH_START(func_args);
#ifndef LADDER
//    node splitting
//    cycle with ture and anti dependency


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl = LEN_1D - 1;
        size_t base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);          // b[i]
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);          // c[i]
            vfloat32m8_t va_next = __riscv_vle32_v_f32m8(&a[base + 1], vl); // a[i+1]
            
            vfloat32m8_t va = __riscv_vfmacc_vv_f32m8(vb, vc, vc, vl);      // b[i] + c[i] * c[i] 
            va = __riscv_vfmacc_vv_f32m8(va, vb, vb, vl);                   // + b[i]*b[i]
            va = __riscv_vfadd_vv_f32m8(va, vc, vl);                        // + c[i]
            __riscv_vse32_v_f32m8(&a[base], va, vl);                  
            vfloat32m8_t vd = __riscv_vfadd_vv_f32m8(va, va_next, vl);      // a[i] + a[i+1]
            __riscv_vse32_v_f32m8(&d[base], vd, vl);

            base += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            real_t anext = a[i+1];                              /* node_split: hoist read above store */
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

real_t s2244_tuned(struct args_t * func_args)
{
    initialise_arrays("s2244");
    BENCH_START(func_args);
#ifndef LADDER
//    node splitting
//    cycle with ture and anti dependency


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl = LEN_1D - 1;
        size_t base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);      // b[i]
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);      // c[i]
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vc, vl); // a[i] = b[i] + c[i]
            __riscv_vse32_v_f32m8(&a[base], va, vl);

            base += vl;
            avl -= vl;
        }
        a[LEN_1D-1] = b[LEN_1D-2] + e[LEN_1D-2];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s251_tuned(struct args_t * func_args)
{
    initialise_arrays("s251");
    BENCH_START(func_args);
#ifndef LADDER
//    scalar and array expansion
//    scalar expansion
    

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
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(b_ptr, vl);      // b[i]
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(c_ptr, vl);      // c[i]
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(d_ptr, vl);      // d[i]
            vfloat32m8_t vs = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl); // s = b[i] + c[i] * d[i]
            vs = __riscv_vfmul_vv_f32m8(vs, vs, vl); // s * s
            __riscv_vse32_v_f32m8(a_ptr, vs, vl); // a[i] = s * s

            a_ptr += vl;
            b_ptr += vl;
            c_ptr += vl;
            d_ptr += vl;
            avl -= vl;
        }
        
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s1251_tuned(struct args_t * func_args)
{
    initialise_arrays("s1251");
    BENCH_START(func_args);
#ifndef LADDER
//    scalar and array expansion
//    scalar expansion


    real_t s;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        size_t avl = LEN_1D;
        real_t *a_ptr = a;
        real_t *b_ptr = b;
        real_t *c_ptr = c;
        real_t *d_ptr = d;
        real_t *e_ptr = e;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(a_ptr, vl);      // a_old[i]
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(b_ptr, vl);      // b_old[i]
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(c_ptr, vl);      // c[i]
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(d_ptr, vl);      // d[i]
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(e_ptr, vl);      // e[i]

            vfloat32m8_t vs = __riscv_vfadd_vv_f32m8(vb, vc, vl);    // s = b_old[i] + c[i]
            vb = __riscv_vfadd_vv_f32m8(va, vd, vl); // b_new[i] = a_old[i] + d[i] 
            va = __riscv_vfmul_vv_f32m8(vs, ve, vl); // a_new[i] = s * e[i]

            __riscv_vse32_v_f32m8(a_ptr, va, vl);
            __riscv_vse32_v_f32m8(b_ptr, vb, vl);

            a_ptr += vl;
            b_ptr += vl;
            c_ptr += vl;
            d_ptr += vl;
            e_ptr += vl;
            avl -= vl;
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s2251_tuned(struct args_t * func_args)
{
    initialise_arrays("s2251");
    BENCH_START(func_args);
#ifndef LADDER
//    scalar and array expansion
//    scalar expansion


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        real_t s = (real_t)0.0;

        // Process i>=1 from tail to head to avoid RAW dependency on b[i + vl -1] when processing from head to tail
        size_t avl = LEN_1D - 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            size_t base = avl - vl; // Block maps to i in [base+1, base+vl]

            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);      // b_old[i-1]
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);      // c[i-1]
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[base + 1], vl);  // e[i]
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[base + 1], vl);  // d[i]
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vb, vc, vl);     // s_old = b_old[i-1] + c[i-1]
            vres = __riscv_vfmul_vv_f32m8(vres, ve, vl);                // a_new[i] = s_old * e[i]
            __riscv_vse32_v_f32m8(&a[base + 1], vres, vl);
            vres = __riscv_vfadd_vv_f32m8(vres, vd, vl);                // b_new[i] = a_new[i] + d[i]
            __riscv_vse32_v_f32m8(&b[base + 1], vres, vl);

            avl -= vl;
        }

        // Preserve scalar recurrence by peeling i=0
        a[0] = s * e[0];
        //s = b[0]+c[0]; // redundant
        b[0] = a[0] + d[0];

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        /* node_split: S3 overwrites b[i], but s carries the ORIGINAL b[i-1]. Preserve old b, then distribute. */
        static real_t bold[LEN_1D];
        for (int i = 0; i < LEN_1D; i++) bold[i] = b[i];
        a[0] = (real_t)0.0;                                       /* s=0 at i=0 → a[0]=0 */
        for (int i = 1; i < LEN_1D; i++) a[i] = (bold[i-1]+c[i-1]) * e[i];
        for (int i = 0; i < LEN_1D; i++) b[i] = a[i]+d[i];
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

real_t s3251_tuned(struct args_t * func_args)
{
    initialise_arrays("s3251");
    BENCH_START(func_args);
#ifndef LADDER
//    scalar and array expansion
//    scalar expansion


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        /*
        for (int i = 0; i < LEN_1D-1; i++){
            a[i+1] = b[i]+c[i];
            b[i]   = c[i]*e[i];
            d[i]   = a[i]*e[i];
        }
        ->
        // Technique: peeling the first and the last iterations and reversing the loop
        a[LEN_1D-1] = b[LEN_1D-2]+c[LEN_1D-2];
        for (int i = LEN_1D-2; i >=1; i--){
            a[i] = b[i-1]+c[i-1];
            b[i] = c[i]*e[i];
            d[i] = a[i]*e[i];
        }
        b[0] = c[0]*e[0];
        d[0] = a[0]*e[0];
        */
        a[LEN_1D-1] = b[LEN_1D-2] + c[LEN_1D-2];
        size_t avl = LEN_1D - 2;
        size_t base = LEN_1D - 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            base -= vl; // Block [base, base+vl-1]

            vfloat32m8_t vb_l1 = __riscv_vle32_v_f32m8(&b[base-1], vl);     // b[i-1]
            vfloat32m8_t vc_l1 = __riscv_vle32_v_f32m8(&c[base-1], vl);     // c[i-1]
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);          // c[i]
            vfloat32m8_t ve = __riscv_vle32_v_f32m8(&e[base], vl);          // e[i]
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb_l1, vc_l1, vl);     // a[i] = b[i-1] + c[i-1]
            __riscv_vse32_v_f32m8(&a[base], va, vl);
            vfloat32m8_t vb = __riscv_vfmul_vv_f32m8(vc, ve, vl);          // b[i] = c[i] * e[i]
            __riscv_vse32_v_f32m8(&b[base], vb, vl);
            vfloat32m8_t vd = __riscv_vfmul_vv_f32m8(va, ve, vl);          // d[i] = a[i] * e[i]
            __riscv_vse32_v_f32m8(&d[base], vd, vl);

            avl -= vl;
        }
        b[0] = c[0] * e[0];
        d[0] = a[0] * e[0];

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s252_tuned(struct args_t * func_args)
{
    initialise_arrays("s252");
    BENCH_START(func_args);
#ifndef LADDER
//    scalar and array expansion
//    loop with ambiguous scalar temporary


    real_t t, s;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        t = (real_t) 0.;
        
        a[0] = b[0] * c[0];
        size_t avl = LEN_1D - 1;
        size_t base = 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);      // b[i]
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);      // c[i]
            vfloat32m8_t vb1 = __riscv_vle32_v_f32m8(&b[base-1], vl);   // b[i-1]
            vfloat32m8_t vc1 = __riscv_vle32_v_f32m8(&c[base-1], vl);   // c[i-1]
            vfloat32m8_t vs = __riscv_vfmul_vv_f32m8(vb, vc, vl);       // s = b[i] * c[i]
            vfloat32m8_t vt = __riscv_vfmul_vv_f32m8(vb1, vc1, vl);     // t = b[i-1] * c[i-1]
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vs, vt, vl);       // a[i] = s + t
            __riscv_vse32_v_f32m8(&a[base], va, vl);

            base += vl;
            avl -= vl;
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s253_tuned(struct args_t * func_args)
{
    initialise_arrays("s253");
    BENCH_START(func_args);
#ifndef LADDER
//    scalar and array expansion
//    scalar expansio assigned under if


    real_t s;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        /*
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] > b[i]) {
                s = a[i] - b[i] * d[i];
                c[i] += s;
                a[i] = s;
            }
        }
        */
        size_t avl = LEN_1D;
        size_t base = 0;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[base], vl);      // a[i]
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);      // b[i]
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[base], vl);      // d[i]
            vbool4_t mask = __riscv_vmfgt_vv_f32m8_b4(va, vb, vl);      // mask = a[i] > b[i]
            vfloat32m8_t vs = __riscv_vfnmsac_vv_f32m8(va, vb, vd, vl); // s = a[i] - b[i] * d[i]
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);      // c[i]
            vc = __riscv_vfadd_vv_f32m8(vc, vs, vl);                    // c[i] += s
            __riscv_vse32_v_f32m8_m(mask, &c[base], vc, vl);            // if mask is true, write back c[i]
            __riscv_vse32_v_f32m8_m(mask, &a[base], vs, vl);            // if mask is true, write back a[i] = s
        
            base += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s254_tuned(struct args_t * func_args)
{
    initialise_arrays("s254");
    BENCH_START(func_args);
#ifndef LADDER
//    scalar and array expansion
//    carry around variable


    real_t x;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        /*
        x = b[LEN_1D-1];
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = (b[i] + x) * (real_t).5;
            x = b[i];
        }
        */
        a[0] = (b[0] + b[LEN_1D-1]) * (real_t).5;
        size_t avl = LEN_1D - 1;
        size_t base = 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);      // b[i]
            vfloat32m8_t vx = __riscv_vle32_v_f32m8(&b[base-1], vl);    // x = b[i-1]
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vx, vl);      // b[i] + x
            va = __riscv_vfmul_vf_f32m8(va, (real_t).5, vl);    // (b[i] + x) * 0.5
            __riscv_vse32_v_f32m8(&a[base], va, vl);

            base += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s255_tuned(struct args_t * func_args)
{
    initialise_arrays("s255");
    BENCH_START(func_args);
#ifndef LADDER
//    scalar and array expansion
//    carry around variables, 2 levels


    real_t x, y;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        //x = b[LEN_1D-1];
        //y = b[LEN_1D-2];
        a[0] = (b[0] + b[LEN_1D-1] + b[LEN_1D-2]) * (real_t).333;
        //a[0] = (b[0] + x + y) * (real_t).333;
        //y = x;
        //x = b[0];
        a[1] = (b[1] + b[0] + b[LEN_1D-1]) * (real_t).333;
        //a[1] = (b[1] + x + y) * (real_t).333;
        //y = x;
        //x = b[1];
        size_t avl = LEN_1D - 2;
        size_t base = 2;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);      // b[i]
            vfloat32m8_t vx = __riscv_vle32_v_f32m8(&b[base-1], vl);    // x = b[i-1]
            vfloat32m8_t vy = __riscv_vle32_v_f32m8(&b[base-2], vl);    // y = b[i-2]
            vfloat32m8_t va = __riscv_vfadd_vv_f32m8(vb, vx, vl);       // b[i] + x
            va = __riscv_vfadd_vv_f32m8(va, vy, vl);       // b[i] + x + y
            va = __riscv_vfmul_vf_f32m8(va, (real_t).333, vl); // (b[i] + x + y) * 0.333
            __riscv_vse32_v_f32m8(&a[base], va, vl);

            base += vl;
            avl -= vl;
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
    BENCH_STOP(func_args);
    return calc_checksum("s255");
}

// %2.5

real_t s256_tuned(struct args_t * func_args)
{
    initialise_arrays("s256");
    BENCH_START(func_args);
#ifndef LADDER
//    scalar and array expansion
//    array expansion


    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        // mismatch for seed = 1802919007 (may be caused by changed order of float operations) without significant reduction on InstCount
        // Pre-compute a (vectorized)
        // a1 = 1.0 - a0
        // a2 = 1.0 - a1 = a0
        // a3 = 1.0 - a2 = 1.0 - a0
        // a4 = 1.0 - a3 = a0
        // ...
        /*
        size_t avl = LEN_2D - 1;
        real_t* ptr_a = a + 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            unsigned int start_parity = (unsigned int)(ptr_a - a) & 0x1;   // 0x0 or 0x1
            vuint32m8_t vid = __riscv_vid_v_u32m8(vl); // local index: vid = [0, 1, 2, 3, ...]
            vuint32m8_t vid_lsb   = __riscv_vand_vx_u32m8(vid, 1, vl); // LSB of vid: odd index -> 1, even index -> 0
            
            // mask true when (start_parity XOR lsb(vid)) == 1 -> odd global index -> 1.0-a0
            // e.g. start_parity == 1 && vid_lsb[j] == 0 -> odd global index -> 1.0-a0
            vuint32m8_t v_xor_result = __riscv_vxor_vx_u32m8(vid_lsb, start_parity, vl);
            vbool4_t mask_parity = __riscv_vmsne_vx_u32m8_b4(v_xor_result, 0, vl); // convert v_xor_result into a mask

            vfloat32m8_t va = __riscv_vmerge_vvm_f32m8(
                __riscv_vfmv_v_f_f32m8(a[0], vl),          // mask=false -> global even -> a0
                __riscv_vfmv_v_f_f32m8(1.0f - a[0], vl),   // mask=true  -> global odd -> 1.0-a0
                mask_parity, vl
            );
            __riscv_vse32_v_f32m8(ptr_a, va, vl);
            ptr_a += vl;
            avl -= vl;
        }
        */
        ///*
        for (int j = 1; j < LEN_2D; j++) {
            a[j] = (real_t)1.0 - a[j - 1];
        }
        //*/
        // Compute aa
        for (int j = 1; j < LEN_2D; j++) {
            size_t avl = LEN_2D;
            real_t* ptr_aa = &aa[j][0];
            real_t* ptr_bb = &bb[j][0];
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t vaj = __riscv_vfmv_v_f_f32m8(a[j], vl); // broadcast a[j]
                vfloat32m8_t vbb = __riscv_vle32_v_f32m8(ptr_bb, vl);
                vfloat32m8_t vdj = __riscv_vfmv_v_f_f32m8(d[j], vl); // broadcast d[j]
                vfloat32m8_t vaa = __riscv_vfmacc_vv_f32m8(vaj, vbb, vdj, vl); // a[j] + bb[j][i]*d[j]
                //vfloat32m8_t vaa = __riscv_vfmul_vv_f32m8(vbb, vdj, vl); // bb[j][i]*d[j]
                //vaa = __riscv_vfadd_vv_f32m8(vaj, vaa, vl); // a[j] + bb[j][i]*d[j]
                __riscv_vse32_v_f32m8(ptr_aa, vaa, vl);
                ptr_aa += vl;
                ptr_bb += vl;
                avl -= vl;
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {   /* interchange: hoist i-invariant a[j] recurrence, vectorize i-loop */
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

real_t s257_tuned(struct args_t * func_args)
{
    initialise_arrays("s257");
    BENCH_START(func_args);
#ifndef LADDER
//    scalar and array expansion
//    array expansion


    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        ptrdiff_t stride = (ptrdiff_t)(sizeof(real_t) * LEN_2D); // stride to move from aa[j][i] to aa[j+1][i]
        for (int i = 1; i < LEN_2D; i++) {
            size_t avl = LEN_2D;
            size_t base = 0;
            real_t ai_new = aa[LEN_2D-1][i] - a[i-1]; // a[i] depends on the old aa[LEN_2D-1][i]
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);
                vfloat32m8_t va_prev = __riscv_vfmv_v_f_f32m8(a[i-1], vl);              // broadcast a[i-1]
                //vuint32m8_t vidx = __riscv_vfmv_v_f_f32m8(LEN_2D, vl);                // broadcast LEN_2D for index calculation
                //vfloat32m8_t vbb = __riscv_vloxei32_v_f32m8(&bb[base][i], vidx, vl);  // gather bb[j][i]
                vfloat32m8_t vbb = __riscv_vlse32_v_f32m8(&bb[base][i], stride, vl);    // gather bb[j][i] with strided load
                //vfloat32m8_t vaa = __riscv_vloxei32_v_f32m8(&aa[base][i], vidx, vl);  // gather aa[j][i]
                vfloat32m8_t vaa = __riscv_vlse32_v_f32m8(&aa[base][i], stride, vl);    // gather aa[j][i] with strided load
                vaa = __riscv_vfsub_vv_f32m8(vaa, va_prev, vl);                         // aa[j][i] - a[i-1]
                vaa = __riscv_vfadd_vv_f32m8(vaa, vbb, vl);                             // aa[j][i] - a[i-1] + bb[j][i]
                //__riscv_vsoxei32_v_f32m8(&aa[base][i], vidx, vaa, vl);                // scatter to aa[j][i]
                __riscv_vsse32_v_f32m8(&aa[base][i], stride, vaa, vl);                  // scatter to aa[j][i] with strided store
                
                base += vl;
                avl -= vl;
            }
            a[i] = ai_new; // last element's value after scatter
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s258_tuned(struct args_t * func_args)
{
    initialise_arrays("s258");
    BENCH_START(func_args);
#ifndef LADDER
//    scalar and array expansion
//    wrap-around scalar under an if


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
            size_t vl = __riscv_vsetvl_e32m8(avl);

            // Load input arrays
            vfloat32m8_t va   = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t vd   = __riscv_vle32_v_f32m8(ptr_d, vl);
            vfloat32m8_t vc   = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t vaa0 = __riscv_vle32_v_f32m8(ptr_aa0, vl);

            // mask element width = SEW/LMUL = 32 / 8 = 4 -> requires 1/4 vector length: vbool4_t
            // mask: a[i] > 0
            vbool4_t mask = __riscv_vmfgt_vf_f32m8_b4(va, 0.0f, vl);

            // d[i] * d[i]
            vfloat32m8_t vdd = __riscv_vfmul_vv_f32m8(vd, vd, vl);

            // Compress active d[i]*d[i] values to the front of the vector
            vfloat32m8_t vdd_compressed = __riscv_vcompress_vm_f32m8(vdd, mask, vl);

            // viota: count of active mask bits strictly before each position
            vuint32m8_t vidx = __riscv_viota_m_u32m8(mask, vl);

            // Build per-element gather index into vdd_compressed:
            //   active lane j   -> vidx[j]     (own compressed slot)
            //   inactive lane j -> vidx[j] - 1 (last active's compressed slot)
            vuint32m8_t vidx_lastactive  = __riscv_vsub_vx_u32m8(vidx, 1, vl); // vidx_lastactive[j] = vidx[j] - 1
            vuint32m8_t vidx_gather = __riscv_vmerge_vvm_u32m8(vidx_lastactive, vidx, mask, vl); // vidx_gather[j] = mask[j] ? vidx[j] : vidx_lastactive[j]

            // Gather per-element s values from compressed d[i]*d[i]
            vfloat32m8_t vs = __riscv_vrgather_vv_f32m8(vdd_compressed, vidx_gather, vl);

            // Fix lanes before the first active element: use incoming scalar s from the previous vector group
            vbool4_t mzero = __riscv_vmseq_vx_u32m8_b4(vidx, 0, vl); // mzero[j] = (vidx[j] == 0)
            vbool4_t nmask = __riscv_vmnand_mm_b4(mask, mask, vl); // nmask = ~(mask & mask) = ~mask
            vbool4_t mfix  = __riscv_vmand_mm_b4(nmask, mzero, vl); // mfix[j] = nmask[j] & mzero[j]
            vs = __riscv_vfmerge_vfm_f32m8(vs, s, mfix, vl); // vs[j] = mfix[j] ? s : vs[j]

            // Update scalar s for the next vector group (last element's s value)
            vfloat32m8_t vtmp = __riscv_vslidedown_vx_f32m8(vs, vl - 1, vl);
            s = __riscv_vfmv_f_s_f32m8_f32(vtmp);

            // b[i] = s * c[i] + d[i]
            vfloat32m8_t vb = __riscv_vfmul_vv_f32m8(vs, vc, vl);
            vb = __riscv_vfadd_vv_f32m8(vb, vd, vl);
            __riscv_vse32_v_f32m8(ptr_b, vb, vl);

            // e[i] = (s + 1) * aa[0][i]
            vfloat32m8_t vsp1 = __riscv_vfadd_vf_f32m8(vs, 1.0f, vl);
            vfloat32m8_t ve   = __riscv_vfmul_vv_f32m8(vsp1, vaa0, vl);
            __riscv_vse32_v_f32m8(ptr_e, ve, vl);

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
#else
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

real_t s261_tuned(struct args_t * func_args)
{
    initialise_arrays("s261");
    BENCH_START(func_args);
#ifndef LADDER
//    scalar and array expansion
//    wrap-around scalar under an if


    real_t t;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl = LEN_1D - 1;
        size_t base = 1;
        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[base], vl);      // c[i]
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[base], vl);      // d[i]
            vfloat32m8_t vt = __riscv_vfmul_vv_f32m8(vc, vd, vl);       // t = c[i] * d[i]
            __riscv_vse32_v_f32m8(&c[base], vt, vl);                    // c[i] = t

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[base], vl);      // a[i]
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[base], vl);      // b[i]
            vfloat32m8_t vc1 = __riscv_vle32_v_f32m8(&c[base-1], vl);   // c[i-1]
            vt = __riscv_vfadd_vv_f32m8(va, vb, vl);                    // t = a[i] + b[i]
            va = __riscv_vfadd_vv_f32m8(vt, vc1, vl);                   // a[i] = t + c[i-1]
            __riscv_vse32_v_f32m8(&a[base], va, vl);
            
            base += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
#if XFORM_STAGE >= 1
    real_t t;
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D; ++i) {   /* mem_reorder: compute c[i] before a[i] reads c[i-1] */
            c[i] = c[i] * d[i];
            a[i] = a[i] + b[i] + c[i-1];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s271_tuned(struct args_t * func_args)
{
    initialise_arrays("s271");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    loop with singularity handling


    for (int nl = 0; nl < 4*iterations; nl++) {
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
#else
    for (int nl = 0; nl < 4*iterations; nl++) {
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

//int s272(real_t t)
real_t s272_tuned(struct args_t * func_args)
{
    initialise_arrays("s272");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    loop with independent conditional

    int t = *(int*)func_args->arg_info;


    for (int nl = 0; nl < iterations; nl++) {
        size_t n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m8_t avec, bvec, cvec, dvec, evec, temp;
        vbool4_t mask;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            evec = __riscv_vle32_v_f32m8(ptr_e, vl);
            mask = __riscv_vmfge_vf_f32m8_b4(evec, t, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, cvec, dvec, vl);
            __riscv_vse32_v_f32m8_m(mask, ptr_a, temp, vl);
            temp = __riscv_vfmacc_vv_f32m8(bvec, cvec, cvec, vl);
            __riscv_vse32_v_f32m8_m(mask, ptr_b, temp, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    int t = *(int*)func_args->arg_info;


    for (int nl = 0; nl < iterations; nl++) {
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

real_t s273_tuned(struct args_t * func_args)
{
    initialise_arrays("s273");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    simple loop with dependent conditional


    for (int nl = 0; nl < iterations; nl++) {
        size_t n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m8_t avec, bvec, cvec, dvec, evec, temp;
        vbool4_t mask;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            evec = __riscv_vle32_v_f32m8(ptr_e, vl);
            avec = __riscv_vfmacc_vv_f32m8(avec, dvec, evec, vl);
            __riscv_vse32_v_f32m8(ptr_a, avec, vl);
            mask = __riscv_vmflt_vf_f32m8_b4(avec, 0, vl);
            temp = __riscv_vfmacc_vv_f32m8(bvec, dvec, evec, vl);
            __riscv_vse32_v_f32m8_m(mask, ptr_b, temp, vl);
            temp = __riscv_vfmacc_vv_f32m8(cvec, avec, dvec, vl);
            __riscv_vse32_v_f32m8(ptr_c, temp, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < iterations; nl++) {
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

real_t s274_tuned(struct args_t * func_args)
{
    initialise_arrays("s274");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    complex loop with dependent conditional


    for (int nl = 0; nl < iterations; nl++) {
        size_t n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m8_t avec, bvec, cvec, dvec, evec, temp;
        vbool4_t mask, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            evec = __riscv_vle32_v_f32m8(ptr_e, vl);
            avec = __riscv_vfmacc_vv_f32m8(cvec, evec, dvec, vl);
            __riscv_vse32_v_f32m8(ptr_a, avec, vl);
            mask = __riscv_vmfgt_vf_f32m8_b4(avec, 0, vl);
            temp = __riscv_vfadd_vv_f32m8(avec, bvec, vl);
            __riscv_vse32_v_f32m8_m(mask, ptr_b, temp, vl);
            mask2 = __riscv_vmnot_m_b4(mask, vl);
            temp = __riscv_vfmul_vv_f32m8(dvec, evec, vl);
            __riscv_vse32_v_f32m8_m(mask2, ptr_a, temp, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < iterations; nl++) {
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

real_t s275_tuned(struct args_t * func_args)
{
    initialise_arrays("s275");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    if around inner loop, interchanging needed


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
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < 10*BENCH_ITERS(iterations, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {   /* interchange + if-conversion: j outer, masked i-loop */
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

real_t s2275_tuned(struct args_t * func_args)
{
    initialise_arrays("s2275");
    BENCH_START(func_args);
#ifndef LADDER
//    loop distribution is needed to be able to interchange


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
#else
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
    BENCH_STOP(func_args);
    return calc_checksum("s2275");
}

// %2.7

real_t s276_tuned(struct args_t * func_args)
{
    initialise_arrays("s276");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    if test using loop index


    int mid = (LEN_1D/2);
    for (int nl = 0; nl < 4*iterations; nl++) {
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
#else
    int mid = (LEN_1D/2);
    for (int nl = 0; nl < 4*iterations; nl++) {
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
real_t s277_tuned(struct args_t * func_args)
{
    initialise_arrays("s277");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    test for dependences arising from guard variable computation.


    /* distribute: S2 (b[i+1], gated by a[i]<0) must fully complete before S1's guard reads the updated b[i] */
    for (int nl = 0; nl < iterations; nl++) {
        {   /* pass 1 (S2): b[i+1] = (a[i]<0) ? c[i]+d[i]*e[i] : b[i+1] */
            size_t n = LEN_1D - 1;
            float *ptr_a = a, *ptr_b = b, *ptr_c = c, *ptr_d = d, *ptr_e = e;
            for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
                vl = __riscv_vsetvl_e32m8(n);
                vfloat32m8_t avec = __riscv_vle32_v_f32m8(ptr_a, vl);
                vfloat32m8_t cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
                vfloat32m8_t dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
                vfloat32m8_t evec = __riscv_vle32_v_f32m8(ptr_e, vl);
                vbool4_t mask1 = __riscv_vmflt_vf_f32m8_b4(avec, 0, vl);
                vfloat32m8_t temp = __riscv_vfmacc_vv_f32m8(cvec, dvec, evec, vl);
                __riscv_vse32_v_f32m8_m(mask1, ptr_b + 1, temp, vl);
            }
        }
        {   /* pass 2 (S1): a[i] += c[i]*d[i] under (a[i]<0 && b[i]<0), b now updated */
            size_t n = LEN_1D - 1;
            float *ptr_a = a, *ptr_b = b, *ptr_c = c, *ptr_d = d;
            for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl) {
                vl = __riscv_vsetvl_e32m8(n);
                vfloat32m8_t avec = __riscv_vle32_v_f32m8(ptr_a, vl);
                vfloat32m8_t bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
                vfloat32m8_t cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
                vfloat32m8_t dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
                vbool4_t mask1 = __riscv_vmflt_vf_f32m8_b4(avec, 0, vl);
                vbool4_t mask2 = __riscv_vmflt_vf_f32m8_b4(bvec, 0, vl);
                vbool4_t mask = __riscv_vmand_mm_b4(mask1, mask2, vl);
                vfloat32m8_t temp = __riscv_vfmacc_vv_f32m8(avec, cvec, dvec, vl);
                __riscv_vse32_v_f32m8_m(mask, ptr_a, temp, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < iterations; nl++) {
        /* distribute: b-writes first — preserves the only cross-iter dep S2(i)->S1(i+1) on b (guard read) */
        for (int i = 0; i < LEN_1D-1; i++) if (a[i] < (real_t)0.) b[i+1] = c[i] + d[i] * e[i];
        for (int i = 0; i < LEN_1D-1; i++) if (a[i] < (real_t)0. && b[i] < (real_t)0.) a[i] += c[i] * d[i];
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < iterations; nl++) {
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

real_t s278_tuned(struct args_t * func_args)
{
    initialise_arrays("s278");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    if/goto to block if-then-else


    for (int nl = 0; nl < iterations; nl++) {
        size_t n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m8_t avec, bvec, cvec, dvec, evec, temp;
        vbool4_t mask1, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            evec = __riscv_vle32_v_f32m8(ptr_e, vl);
            mask1 = __riscv_vmfgt_vf_f32m8_b4(avec, 0, vl);
            mask2 = __riscv_vmnot_m_b4(mask1, vl);
            temp = __riscv_vfmacc_vv_f32m8(__riscv_vfneg_v_f32m8(cvec, vl), dvec, evec, vl);
            __riscv_vse32_v_f32m8_m(mask1, ptr_c, temp, vl);
            temp = __riscv_vfmacc_vv_f32m8(__riscv_vfneg_v_f32m8(bvec, vl), dvec, evec, vl);
            __riscv_vse32_v_f32m8_m(mask2, ptr_b, temp, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            temp = __riscv_vfmacc_vv_f32m8(bvec, cvec, dvec, vl);
            __riscv_vse32_v_f32m8(ptr_a, temp, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < iterations; nl++) {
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

real_t s279_tuned(struct args_t * func_args)
{
    initialise_arrays("s279");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    vector if/gotos


    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        size_t n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m8_t avec, bvec, cvec, dvec, evec, temp;
        vbool4_t mask1, mask2, mask3;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            evec = __riscv_vle32_v_f32m8(ptr_e, vl);
            mask1 = __riscv_vmfgt_vf_f32m8_b4(avec, 0, vl);
            temp = __riscv_vfmacc_vv_f32m8(__riscv_vfneg_v_f32m8(cvec, vl), evec, evec, vl);
            __riscv_vse32_v_f32m8_m(mask1, ptr_c, temp, vl);
            mask2 = __riscv_vmnot_m_b4(mask1, vl);
            temp = __riscv_vfmacc_vv_f32m8(__riscv_vfneg_v_f32m8(bvec, vl), dvec, dvec, vl);
            __riscv_vse32_v_f32m8_m(mask2, ptr_b, temp, vl);
            mask3 = __riscv_vmfgt_vv_f32m8_b4(bvec, avec, vl);
            mask1 = __riscv_vmand_mm_b4(mask2, mask3, vl);
            temp = __riscv_vfmacc_vv_f32m8(cvec, dvec, evec, vl);
            __riscv_vse32_v_f32m8_m(mask1, ptr_c, temp, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            temp = __riscv_vfmacc_vv_f32m8(bvec, cvec, dvec, vl);
            __riscv_vse32_v_f32m8(ptr_a, temp, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s1279_tuned(struct args_t * func_args)
{
    initialise_arrays("s1279");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    vector if/gotos


    for (int nl = 0; nl < iterations; nl++) {
        size_t n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m8_t avec, bvec, cvec, dvec, evec, temp;
        vbool4_t mask, mask1, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            evec = __riscv_vle32_v_f32m8(ptr_e, vl);
            mask1 = __riscv_vmflt_vf_f32m8_b4(avec, 0, vl);
            mask2 = __riscv_vmfgt_vv_f32m8_b4(bvec, avec, vl);
            mask = __riscv_vmand_mm_b4(mask1, mask2, vl);
            temp = __riscv_vfmacc_vv_f32m8(cvec, dvec, evec, vl);
            __riscv_vse32_v_f32m8_m(mask, ptr_c, temp, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < iterations; nl++) {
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
real_t s2710_tuned(struct args_t * func_args)
{
    initialise_arrays("s2710");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    scalar and vector ifs

    int x = *(int*)func_args->arg_info;


    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        size_t n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        vfloat32m8_t avec, bvec, cvec, dvec, evec, temp;
        vbool4_t mask1, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            evec = __riscv_vle32_v_f32m8(ptr_e, vl);
            mask1 = __riscv_vmfgt_vv_f32m8_b4(avec, bvec, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, bvec, dvec, vl);
            __riscv_vse32_v_f32m8_m(mask1, ptr_a, temp, vl);
            if (LEN_1D > 10) {
                temp = __riscv_vfmacc_vv_f32m8(cvec, dvec, dvec, vl);
                __riscv_vse32_v_f32m8_m(mask1, ptr_c, temp, vl);
            } else {
                temp = __riscv_vfadd_vf_f32m8(__riscv_vfmul_vv_f32m8(dvec, evec, vl), 1., vl);
                __riscv_vse32_v_f32m8_m(mask1, ptr_c, temp, vl);
            }
            mask2 = __riscv_vmnot_m_b4(mask1, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, evec, evec, vl);
            __riscv_vse32_v_f32m8_m(mask2, ptr_b, temp, vl);
            if (x > 0) {
                temp = __riscv_vfmacc_vv_f32m8(avec, dvec, dvec, vl);
                __riscv_vse32_v_f32m8_m(mask2, ptr_c, temp, vl);
            } else {
                temp = __riscv_vfmacc_vv_f32m8(cvec, evec, evec, vl);
                __riscv_vse32_v_f32m8_m(mask2, ptr_c, temp, vl);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s2711_tuned(struct args_t * func_args)
{
    initialise_arrays("s2711");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    semantic if removal


    for (int nl = 0; nl < 4*iterations; nl++) {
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
#else
    for (int nl = 0; nl < 4*iterations; nl++) {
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

real_t s2712_tuned(struct args_t * func_args)
{
    initialise_arrays("s2712");
    BENCH_START(func_args);
#ifndef LADDER
//    control flow
//    if to elemental min


    for (int nl = 0; nl < 4*iterations; nl++) {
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
#else
    for (int nl = 0; nl < 4*iterations; nl++) {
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

real_t s281_tuned(struct args_t * func_args)
{
    initialise_arrays("s281");
    BENCH_START(func_args);
#ifndef LADDER
//    crossing thresholds
//    index set splitting
//    reverse data access


    real_t x;
    for (int nl = 0; nl < iterations; nl++) {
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
#else
#if XFORM_STAGE >= 1
    real_t x;
    for (int nl = 0; nl < iterations; nl++) {
        /* split at N/2: the reverse read a[N-i-1] crosses the write a[i] there; each half is disjoint read/write */
        for (int i = 0; i < LEN_1D/2; i++) {          /* reads OLD upper half */
            real_t xx = a[LEN_1D-i-1] + b[i] * c[i];
            a[i] = xx-(real_t)1.0; b[i] = xx;
        }
        for (int i = LEN_1D/2; i < LEN_1D; i++) {     /* reads NEW lower half (written above) */
            real_t xx = a[LEN_1D-i-1] + b[i] * c[i];
            a[i] = xx-(real_t)1.0; b[i] = xx;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    real_t x;
    for (int nl = 0; nl < iterations; nl++) {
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

real_t s1281_tuned(struct args_t * func_args)
{
    initialise_arrays("s1281");
    BENCH_START(func_args);
#ifndef LADDER
//    crossing thresholds
//    index set splitting
//    reverse data access


    real_t x;
    for (int nl = 0; nl < 4*iterations; nl++) {
        int n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;

        for(size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            vfloat32m8_t avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            vfloat32m8_t bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            vfloat32m8_t cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            vfloat32m8_t dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            vfloat32m8_t evec = __riscv_vle32_v_f32m8(ptr_e, vl);

            vfloat32m8_t res = __riscv_vfmacc_vv_f32m8(evec, avec, dvec, vl);   // e + a*d
            vfloat32m8_t res1 = __riscv_vfmacc_vv_f32m8(res, bvec, cvec, vl);   // res + b*c

            // ares = x - 1.0
            vfloat32m8_t ares = __riscv_vfsub_vf_f32m8(res1, 1.0f, vl);

            __riscv_vse32_v_f32m8(ptr_a, ares, vl);  // a[i] = x - 1.0
            __riscv_vse32_v_f32m8(ptr_b, res1, vl);  // b[i] = x
        }
        /*for (int i = 0; i < LEN_1D; i++) {
            x = b[i]*c[i] + a[i]*d[i] + e[i];
            a[i] = x-(real_t)1.0;
            b[i] = x;
        }*/
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    real_t x;
    for (int nl = 0; nl < 4*iterations; nl++) {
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

real_t s291_tuned(struct args_t * func_args)
{
    initialise_arrays("s291");
    BENCH_START(func_args);
#ifndef LADDER
//    loop peeling
//    wrap around variable, 1 level


    int im1;
    for (int nl = 0; nl < 2*iterations; nl++) {
        // i=0：邊界特例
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
#else
#if XFORM_STAGE >= 1
    int im1;
    for (int nl = 0; nl < 2*iterations; nl++) {
        /* peel wraparound i=0 + induction_substitution (im1 -> i-1) */
        a[0] = (b[0] + b[LEN_1D-1]) * (real_t).5;
        for (int i = 1; i < LEN_1D; i++) a[i] = (b[i] + b[i-1]) * (real_t).5;
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    int im1;
    for (int nl = 0; nl < 2*iterations; nl++) {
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

real_t s292_tuned(struct args_t * func_args)
{
    initialise_arrays("s292");
    BENCH_START(func_args);
#ifndef LADDER
//    loop peeling
//    wrap around variable, 2 levels
//    similar to S291



    for (int nl = 0; nl < iterations; nl++) {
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
#else
#if XFORM_STAGE >= 1
    int im1, im2;
    for (int nl = 0; nl < iterations; nl++) {
        /* peel the 2 wraparound iters + induction_substitution (im1->i-1, im2->i-2) */
        a[0] = (b[0] + b[LEN_1D-1] + b[LEN_1D-2]) * (real_t).333;
        a[1] = (b[1] + b[0]        + b[LEN_1D-1]) * (real_t).333;
        for (int i = 2; i < LEN_1D; i++)
            a[i] = (b[i] + b[i-1] + b[i-2]) * (real_t).333;
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    int im1, im2;
    for (int nl = 0; nl < iterations; nl++) {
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

real_t s293_tuned(struct args_t * func_args)
{
    initialise_arrays("s293");
    BENCH_START(func_args);
#ifndef LADDER
//    loop peeling
//    a(i)=a(0) with actual dependence cycle, loop is vectorizable


    for (int nl = 0; nl < 4*iterations; nl++) {
        size_t n = LEN_1D;
        float a0 = a[0];
        float *ptr_a = a + 1;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            vfloat32m8_t a0vec = __riscv_vfmv_v_f_f32m8(a0, vl);
            __riscv_vse32_v_f32m8(ptr_a, a0vec, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
    
#else
    for (int nl = 0; nl < 4*iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = a[0];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s293");
}

real_t s2101_tuned(struct args_t * func_args)
{
    initialise_arrays("s2101");
    BENCH_START(func_args);
#ifndef LADDER
//    diagonals
//    main diagonal calculation
//    jump in data access


    // 每跨一個對角元素 = (LEN_2D + 1) 個 float = (LEN_2D + 1) * 4 bytes
    const uint32_t stride_bytes = (LEN_2D + 1) * sizeof(float);
    for (int nl = 0; nl < 10*iterations; nl++) {
        size_t avl = LEN_2D;
        size_t i = 0;

        while (avl > 0){
            size_t vl = __riscv_vsetvl_e32m8(avl);

            //產生 [0, 1, 2, ..., vl-1] 的 index 向量
            vuint32m8_t idx        = __riscv_vid_v_u32m8(vl);
            vuint32m8_t idx_shift  = __riscv_vadd_vx_u32m8(idx, (uint32_t)i, vl);
            vuint32m8_t offset     = __riscv_vmul_vx_u32m8(idx_shift, stride_bytes, vl);

            vfloat32m8_t avec = __riscv_vluxei32_v_f32m8((const float*)aa, offset, vl); 
            vfloat32m8_t bvec = __riscv_vluxei32_v_f32m8((const float*)bb, offset, vl);
            vfloat32m8_t cvec = __riscv_vluxei32_v_f32m8((const float*)cc, offset, vl);

            avec = __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);
            
            __riscv_vsuxei32_v_f32m8((float*)aa, offset, avec, vl); 

            avl -= vl;
            i += vl;
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < 10*iterations; nl++) {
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

real_t s2102_tuned(struct args_t * func_args)
{
    initialise_arrays("s2102");
    BENCH_START(func_args);
#ifndef LADDER
//    diagonals
//    identity matrix, best results vectorize both inner and outer loops


    const uint32_t stride_bytes = (LEN_2D+1)*sizeof(float);
    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        for(int i = 0;i < LEN_2D; i++){
            size_t avl = LEN_2D;
            size_t j =0;

            while(avl > 0){
                size_t vl = __riscv_vsetvl_e32m8(avl);
                //全部清0
                vfloat32m8_t zero = __riscv_vfmv_v_f_f32m8(0., vl);
                __riscv_vse32_v_f32m8(&aa[i][j], zero, vl);
                j += vl;
                avl -= vl;
            }
        }
        //對角線1
        size_t avl = LEN_2D;
        size_t i = 0;

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);

            vuint32m8_t idx       = __riscv_vid_v_u32m8(vl);
            vuint32m8_t idx_shift = __riscv_vadd_vx_u32m8(idx, (uint32_t)i, vl);
            vuint32m8_t offset = __riscv_vmul_vx_u32m8(idx_shift, stride_bytes, vl);

            vfloat32m8_t one = __riscv_vfmv_v_f_f32m8(1.0f, vl);
            __riscv_vsuxei32_v_f32m8((float *)aa, offset, one, vl);

            i   += vl;
            avl -= vl;
        }
        

        
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s2111_tuned(struct args_t * func_args)
{
    initialise_arrays("s2111");
    BENCH_START(func_args);
#ifndef LADDER
    // 反對角線 stride：(j,i) → (j+1, i-1) 差 (LEN_2D-1) 個 float
    const ptrdiff_t stride_bytes = (LEN_2D - 1) * sizeof(float);

    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {

        for (int d = 2; d <= 2*(LEN_2D-1); d++) {
            int j_lo = (d <= LEN_2D) ? 1           : (d - LEN_2D + 1);
            int j_hi = (d <= LEN_2D) ? (d - 1)     : (LEN_2D - 1);
            // i = d - j，需滿足 1 <= i <= LEN_2D-1
            // → j_lo = max(1, d-LEN_2D+1), j_hi = min(d-1, LEN_2D-1)

            int diag_len = j_hi - j_lo + 1;
            if (diag_len <= 0) continue;

            float *ptr_dst  = &aa[j_lo][d - j_lo];
            float *ptr_left = &aa[j_lo][d - j_lo - 1];  // aa[j][i-1]
            float *ptr_up   = &aa[j_lo - 1][d - j_lo];  // aa[j-1][i]

            int avl = diag_len;
            while (avl > 0) {
                size_t vl = __riscv_vsetvl_e32m8(avl);

                // 固定 stride load，沿反對角線方向
                vfloat32m8_t left = __riscv_vlse32_v_f32m8(ptr_left, stride_bytes, vl);
                vfloat32m8_t up   = __riscv_vlse32_v_f32m8(ptr_up,   stride_bytes, vl);

                vfloat32m8_t res  = __riscv_vfadd_vv_f32m8(left, up, vl);
                res = __riscv_vfdiv_vf_f32m8(res, 1.9f, vl);

                // 固定 stride store
                __riscv_vsse32_v_f32m8(ptr_dst, stride_bytes, res, vl);

                // 沿對角線前進 vl 個點
                ptr_left += vl * (LEN_2D - 1);
                ptr_up   += vl * (LEN_2D - 1);
                ptr_dst  += vl * (LEN_2D - 1);
                avl      -= vl;
            }
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        /* wavefront skew: iterate anti-diagonals dg=i+j; elements on a diagonal are independent (transform, not a capability) */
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

// **********************************************************
//                                *
//            IDIOM RECOGNITION            *
//                                *
// **********************************************************

// %3.1

real_t s311_tuned(struct args_t *func_args)
{
    initialise_arrays("s311");
    BENCH_START(func_args);
#ifndef LADDER
//    reductions
//    sum reduction

    real_t sum;
    for (int nl = 0; nl < iterations*10; nl++) {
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
            vsum = __riscv_vfadd_vv_f32m8(vsum, avec, vl);//vsum[0:vl-1] += avec[0:vl-1]
        }

        vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);//vred = sum of vsum[0:vl-1]
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);//sum = vred[0]
        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }
#else
    real_t sum;
    for (int nl = 0; nl < iterations*10; nl++) {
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

real_t test_tuned(real_t* A){
  real_t s = (real_t)0.0;
  for (int i = 0; i < 4; i++)
    s += A[i];
  return s;
}

real_t s31111_tuned(struct args_t * func_args)
{
    initialise_arrays("s31111");
    BENCH_START(func_args);
#ifndef LADDER
//    reductions
//    sum reduction


    real_t sum;
    for (int nl = 0; nl < 2000*iterations; nl++) {
        size_t n = 32;
        float *ptr_a = a;
        size_t vl;

        vfloat32m8_t vsum;
        vfloat32m1_t vinit, vred;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        for(; n>0 ; n-=vl, ptr_a+=vl){
            vl = __riscv_vsetvl_e32m8(n);
            vfloat32m8_t v = __riscv_vle32_v_f32m8(ptr_a, vl);
            vsum = __riscv_vfadd_vv_f32m8(vsum, v, vl);//vsum[0:vl-1] += v[0:vl-1]
        }

        vinit = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vinit, vlmax);//vred = sum of vsum[0:vl-1]
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);//sum = vred[0]

        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }
#else
    real_t sum;
    for (int nl = 0; nl < 2000*iterations; nl++) {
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

real_t s312_tuned(struct args_t *func_args)
{
    initialise_arrays("s312");
    BENCH_START(func_args);
#ifndef LADDER
//    reductions
//    product reduction


    real_t prod = 0.0f;

    for (int nl = 0; nl < 10 * iterations; nl++) {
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
#else
    real_t prod;
    for (int nl = 0; nl < 10*iterations; nl++) {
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
real_t s313_tuned(struct args_t * func_args)
{
    initialise_arrays("s313");
    BENCH_START(func_args);
#ifndef LADDER
//    reductions
//    dot product


    real_t dot;
    for (int nl = 0; nl < iterations*5; nl++) {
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
            vsum = __riscv_vfmacc_vv_f32m8(vsum, avec, bvec, vl);//vsum[0:vl-1] += avec[0:vl-1] * bvec[0:vl-1]   
        }

        vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);
        dot = __riscv_vfmv_f_s_f32m1_f32(vred);

        dummy(a, b, c, d, e, aa, bb, cc, dot);
    }

    BENCH_STOP(func_args);
    return dot;
#else
    real_t dot;
    for (int nl = 0; nl < iterations*5; nl++) {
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
real_t s314_tuned(struct args_t * func_args)
{
    initialise_arrays("s314");
    BENCH_START(func_args);
#ifndef LADDER
//    reductions
//    if to max reduction


    real_t x;
    for (int nl = 0; nl < iterations*5; nl++) {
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
            vmax = __riscv_vfmax_vv_f32m8(vmax, avec, vl);//vmax[0:vl-1] = max(vmax[0:vl-1], avec[0:vl-1])
        }

        vinit = __riscv_vfmv_v_f_f32m1(a[0], 1);
        vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);//vred = max of vmax[0:vl-1]
        x = __riscv_vfmv_f_s_f32m1_f32(vred);

        dummy(a, b, c, d, e, aa, bb, cc, x);
    }

    BENCH_STOP(func_args);
    return x;
#else
#if XFORM_STAGE >= 1
    real_t x;
    for (int nl = 0; nl < iterations*5; nl++) {
        x = a[0];
        /* under -ffast-math the if-form max reduction vectorizes directly (vfredmax) — no rewrite needed */
        for (int i = 0; i < LEN_1D; i++) if (a[i] > x) x = a[i];
        dummy(a, b, c, d, e, aa, bb, cc, x);
    }

    BENCH_STOP(func_args);
    return x;
#else
    real_t x;
    for (int nl = 0; nl < iterations*5; nl++) {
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
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s314");
}

// %3.1

/*real_t s315_tuned(struct args_t * func_args)
{
    initialise_arrays("s315");
    BENCH_START(func_args);

    for (int i = 0; i < LEN_1D; i++)
        a[i] = (i * 7) % LEN_1D;

    real_t x;
    int64_t index;

    for (int nl = 0; nl < iterations; nl++) {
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

        index = 0;
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] == x) {
                index = i;
                break;
            }
        }

        real_t chksum = x + (real_t)index;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }

    BENCH_STOP(func_args);
    return index + x + 1;
}*/
real_t s315_tuned(struct args_t * func_args)
{
    initialise_arrays("s315");
    BENCH_START(func_args);
#ifndef LADDER
    for (int i = 0; i < LEN_1D; i++)
        a[i] = (i * 7) % LEN_1D;

    real_t x, chksum;
    int64_t index;

    for (int nl = 0; nl < iterations; nl++) {

        size_t n = LEN_1D;
        float *ptr_a = a;
        size_t vl;

        vfloat32m8_t avec, vmax;
        vfloat32m1_t vinit, vred;

        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vmax = __riscv_vfmv_v_f_f32m8(a[0], vlmax);

        // find max value
        for (; n > 0; n -= vl, ptr_a += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            vmax = __riscv_vfmax_vv_f32m8(vmax, avec, vl);
        }

        vinit = __riscv_vfmv_v_f_f32m1(a[0], 1);
        vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);
        x = __riscv_vfmv_f_s_f32m1_f32(vred);

        // chunk search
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

        // refine inside chunk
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
#else
    for (int i = 0; i < LEN_1D; i++)
        a[i] = (i * 7) % LEN_1D;

    real_t x, chksum;
    int index;
    for (int nl = 0; nl < iterations; nl++) {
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

// %3.1

real_t s316_tuned(struct args_t * func_args)
{
    initialise_arrays("s316");
    BENCH_START(func_args);
#ifndef LADDER
//    reductions
//    if to min reduction


    real_t x;
    for (int nl = 0; nl < iterations*5; nl++) {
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
#else
#if XFORM_STAGE >= 1
    real_t x;
    for (int nl = 0; nl < iterations*5; nl++) {
        x = a[0];
        /* under -ffast-math the if-form min reduction vectorizes directly (vfredmin) */
        for (int i = 1; i < LEN_1D; ++i) if (a[i] < x) x = a[i];
        dummy(a, b, c, d, e, aa, bb, cc, x);
    }

    BENCH_STOP(func_args);
    return x;
#else
    real_t x;
    for (int nl = 0; nl < iterations*5; nl++) {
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
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s316");
}
// %3.1

real_t s317_tuned(struct args_t * func_args)
{
    initialise_arrays("s317");
    BENCH_START(func_args);
#ifndef LADDER
//    reductions
//    product reductio vectorize with
//    1. scalar expansion of factor, and product reduction
//    2. closed form solution: q = factor**n


    real_t q;
    for (int nl = 0; nl < 5*iterations; nl++) {
        size_t n = LEN_1D/2;
        size_t vl;

        vfloat32m8_t vprod, vfactor;
        size_t vlmax = __riscv_vsetvlmax_e32m8();

        q = 1.0f;

        vprod = __riscv_vfmv_v_f_f32m8(1.0f, vlmax);
        vfactor = __riscv_vfmv_v_f_f32m8(0.99f, vlmax);

        while(n >= vlmax){
            vprod = __riscv_vfmul_vv_f32m8(vprod, vfactor, vlmax);
            n -= vlmax;
        }

        float temp[vlmax];
        __riscv_vse32_v_f32m8(temp, vprod, vlmax);

        for(size_t i = 0; i < vlmax; i++) {
            q *= temp[i];
        }

        for(size_t i = 0; i < n; i++) {
            q *= 0.99f;
        }

        dummy(a, b, c, d, e, aa, bb, cc, q);
    }

    BENCH_STOP(func_args);
    return q;
#else
    real_t q;
    for (int nl = 0; nl < 5*iterations; nl++) {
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

//int s318( int inc)
real_t s318_tuned(struct args_t * func_args)
{
    initialise_arrays("s318");
    BENCH_START(func_args);
#ifndef LADDER
//    reductions
//    isamax, max absolute value, increments not equal to 1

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
            vfloat32m8_t vabs_avec =__riscv_vfsgnjx_vv_f32m8(avec, avec, vl);//vabs_avec[0:vl-1] = fabsf(avec[0:vl-1])
            vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(max, 1);
            vfloat32m1_t vred = __riscv_vfredmax_vs_f32m8_f32m1(vabs_avec, vinit, vl);//vred = max of vabs_avec[0:vl-1] and max
            float temp = __riscv_vfmv_f_s_f32m1_f32(vred);//temp = vred[0]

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
            vbool4_t mask = __riscv_vmfeq_vf_f32m8_b4(vabs_avec, max, vl);//mask[i] = (vabs_avec[i] == max) ? 1 : 0
            long long first = __riscv_vfirst_m_b4(mask, vl);//first = index of first set bit in mask 
            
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
#else
#if XFORM_STAGE >= 1
    int inc = *(int*)func_args->arg_info;


    int k, index;
    real_t max, chksum;
    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        k = 0;
        index = 0;
        max = ABS(a[0]);
        k += inc;
        for (int i = 1; i < LEN_1D; i++) {   /* if_conversion (goto->predicate); residual = argmax reduction */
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

real_t s319_tuned(struct args_t * func_args)
{
    initialise_arrays("s319");
    BENCH_START(func_args);
#ifndef LADDER
//    reductions
//    coupled reductions


    real_t sum;
    for (int nl = 0; nl < 2*iterations; nl++){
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
        vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vzero, vlmax);//vred = sum of vsum[0:vl-1]
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);//sum = vred[0]
        dummy(a, b, c, d, e, aa, bb, cc, sum);

    }

    BENCH_STOP(func_args);
    return sum;
#else
    real_t sum;
    for (int nl = 0; nl < 2*iterations; nl++) {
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
/*real_t s319_tuned(struct args_t * func_args)
{

//    reductions
//    coupled reductions

    initialise_arrays("s319");
    BENCH_START(func_args);

    real_t sum;
    for (int nl = 0; nl < 2*iterations; nl++){
        sum = 0.0f;
        size_t n =LEN_1D;
        float *ptr_a = a, *ptr_b = b, *ptr_c = c, *ptr_d = d, *ptr_e = e;
        size_t vl;

        vfloat32m8_t avec, bvec, cvec, dvec, evec;

        for (; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            evec = __riscv_vle32_v_f32m8(ptr_e, vl);

            avec = __riscv_vfadd_vv_f32m8(cvec, dvec, vl);
            bvec = __riscv_vfadd_vv_f32m8(cvec, evec, vl);

            __riscv_vse32_v_f32m8(ptr_a, avec, vl);
            __riscv_vse32_v_f32m8(ptr_b, bvec, vl);

            for(size_t i = 0; i < vl; i++) {
                sum += ptr_a[i];
                sum += ptr_b[i];
            }

        }
        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }

    BENCH_STOP(func_args);
    return sum;
}*/

// %3.1

real_t s3110_tuned(struct args_t * func_args)
{
    initialise_arrays("s3110");
    BENCH_START(func_args);
#ifndef LADDER
//    reductions
//    if to max with index reductio 2 dimensions
//    similar to S315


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

            // Part 1: find row max
            for (; n > 0; n -= vl, ptr += vl) {
                vl = __riscv_vsetvl_e32m8(n);
                avec = __riscv_vle32_v_f32m8(ptr, vl);
                vmax = __riscv_vfmax_vv_f32m8(vmax, avec, vl);
            }

            vinit = __riscv_vfmv_v_f_f32m1(aa[i][0], 1);
            vred = __riscv_vfredmax_vs_f32m8_f32m1(vmax, vinit, vlmax);
            real_t row_max = __riscv_vfmv_f_s_f32m1_f32(vred);

            // Part 2: find first y such that aa[i][y] == row_max
            size_t base = 0;
            size_t chunk_vl = 0;

            n = LEN_2D;
            ptr = &aa[i][0];

            for(;n>0; n-=vl, ptr+=vl, base+=vl){
                vl = __riscv_vsetvl_e32m8(n);
                avec = __riscv_vle32_v_f32m8(ptr, vl);
                vbool4_t mask = __riscv_vmfeq_vf_f32m8_b4(avec, row_max, vl);//mask[i] = (avec[i] == row_max) ? 1 : 0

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

            // Part 3: compare row_max with global max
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
#else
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

real_t s13110_tuned(struct args_t * func_args)
{
    initialise_arrays("s13110");
    BENCH_START(func_args);
//    reductions
//    max reduction, 2 dimensions (no index) -- distinct from s3110's argmax
#ifndef LADDER
    /* oracle: vfmax accumulate across all rows into a vector, then one vfredmax to scalar */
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
#else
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

real_t s3111_tuned(struct args_t * func_args)
{
    initialise_arrays("s3111");
    BENCH_START(func_args);
#ifndef LADDER
//    reductions
//    conditional sum reduction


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

            mask = __riscv_vmfgt_vf_f32m8_b4(avec, 0.0f, vl);//mask[i] = (avec[i] > 0) ? 1 : 0
            vsum = __riscv_vfadd_vv_f32m8_m(mask, vsum, avec, vl);
        }
        vinit = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vinit, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);

        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }

    BENCH_STOP(func_args);
    return sum;
#else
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


real_t s3112_tuned(struct args_t * func_args)
{
    initialise_arrays("s3112");
    BENCH_START(func_args);
#ifndef LADDER
    // max chunks: LEN_1D / vlmin, vlmin = VLEN_min(128b)*LMUL(8)/SEW(32) = 32
    float carries[LEN_1D / 32 + 1];

    real_t sum = 0.0f;
    for (int nl = 0; nl < iterations; nl++) {

        // Pass 1: vfredusum per chunk → compute carries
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

        // Pass 2: within-chunk Hillis-Steele (no mask) + add carry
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
#else
    real_t sum;
    for (int nl = 0; nl < iterations; nl++) {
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

// %3.1

real_t s3113_tuned(struct args_t * func_args)
{
    initialise_arrays("s3113");
    BENCH_START(func_args);
#ifndef LADDER
//    reductions
//    maximum of absolute value

    real_t max;
    for (int nl = 0; nl < iterations*4; nl++){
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
#else
#if XFORM_STAGE >= 1
    real_t max;
    for (int nl = 0; nl < iterations*4; nl++) {
        max = ABS(a[0]);
        /* under -ffast-math the if-form max reduction over |a[i]| vectorizes directly */
        for (int i = 0; i < LEN_1D; i++) if ((ABS(a[i])) > max) max = ABS(a[i]);
        dummy(a, b, c, d, e, aa, bb, cc, max);
    }

    BENCH_STOP(func_args);
    return max;
#else
    real_t max;
    for (int nl = 0; nl < iterations*4; nl++) {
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
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s3113");
}

// %3.2

real_t s321_tuned(struct args_t * func_args)
{
    initialise_arrays("s321");
    BENCH_START(func_args);
#ifndef LADDER
//    recurrences
//    first order linear recurrence
//    a[i] = a[i] + a[i-1] * b[i]  =>  x[i] = c[i] + d[i]*x[i-1]
//    parallel prefix scan on (c,d) with operator (c2+d2*c1, d2*d1)


    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        real_t prev = a[0];
        size_t avl = LEN_1D - 1;
        real_t *ptr_a = &a[1];
        real_t *ptr_b = &b[1];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m4(avl);

            // c[k] = a0[k], d[k] = b[k]
            vfloat32m4_t vc = __riscv_vle32_v_f32m4(ptr_a, vl);
            vfloat32m4_t vd = __riscv_vle32_v_f32m4(ptr_b, vl);

            // Parallel prefix scan: (c,d) ⊕ (c',d') = (c'+d'*c, d'*d)
            for (size_t s = 1; s < vl; s *= 2) {
                // Slide: get values from position k-s
                vfloat32m4_t vc_zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                vfloat32m4_t vd_one  = __riscv_vfmv_v_f_f32m4(1.0f, vl);
                vfloat32m4_t vc_slid = __riscv_vslideup_vx_f32m4(vc_zero, vc, s, vl);
                vfloat32m4_t vd_slid = __riscv_vslideup_vx_f32m4(vd_one, vd, s, vl);

                // c = c + d * c_slid
                vc = __riscv_vfmacc_vv_f32m4(vc, vd, vc_slid, vl);
                // d = d * d_slid
                vd = __riscv_vfmul_vv_f32m4(vd, vd_slid, vl);
            }

            // Apply initial condition: x[k] = C[k] + D[k] * prev
            vfloat32m4_t vresult = __riscv_vfmacc_vf_f32m4(vc, prev, vd, vl);
            __riscv_vse32_v_f32m4(ptr_a, vresult, vl);

            // Extract last element as prev for next chunk
            vfloat32m4_t vlast = __riscv_vslidedown_vx_f32m4(vresult, vl - 1, vl);
            prev = __riscv_vfmv_f_s_f32m4_f32(vlast);

            ptr_a += vl;
            ptr_b += vl;
            avl -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s322_tuned(struct args_t * func_args)
{
    initialise_arrays("s322");
    BENCH_START(func_args);
#ifndef LADDER
//    recurrences
//    second order linear recurrence
//    a[i]=a[i]+b[i]a[i−1]+c[i]a[i−2] -> V[i]=M[i]V[i−1]+A[i]
//    (A2​,M2​)∘(A1​,M1​)=(A2​+M2​A1​,M2​M1​)


    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        //a[i] = a[i] + a[i - 1] * b[i] + a[i - 2] * c[i];
        // 初始條件：prev = [a[1], a[0]]^T
        real_t prev0 = a[1];   // x[i-1]
        real_t prev1 = a[0];   // x[i-2]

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
            /*
            a[i]   =  b[i] c[i]  *  a[i-1]  + a[i]
            a[i-1]    1    0        a[i-2]    0

            V[i]   =  M[i]       *  V[i-1]  + A[i]
            */
            vfloat32m2_t vA0 = va;// A[i][0] = a[i]
            vfloat32m2_t vA1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);// A[i][1] = 0
            vfloat32m2_t vM00 = vb;// M[0][0] = b[i]
            vfloat32m2_t vM01 = vc;// M[0][1] = c[i]
            vfloat32m2_t vM10 = __riscv_vfmv_v_f_f32m2(1.0f, vl);  // M[1][0] = 1
            vfloat32m2_t vM11 = __riscv_vfmv_v_f_f32m2(0.0f, vl);  // M[1][1] = 0

            vfloat32m2_t zero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            vfloat32m2_t one  = __riscv_vfmv_v_f_f32m2(1.0f, vl);
            for (size_t s = 1; s < vl; s *= 2) {
                // slide left operand (index k-s)
                vfloat32m2_t sA0  = __riscv_vslideup_vx_f32m2(zero, vA0,  s, vl);
                vfloat32m2_t sA1  = __riscv_vslideup_vx_f32m2(zero, vA1,  s, vl);
                
                /*
                補
                1 0
                0 1
                */
                vfloat32m2_t sM00 = __riscv_vslideup_vx_f32m2(one,  vM00, s, vl);
                vfloat32m2_t sM01 = __riscv_vslideup_vx_f32m2(zero, vM01, s, vl);
                vfloat32m2_t sM10 = __riscv_vslideup_vx_f32m2(zero, vM10, s, vl);
                vfloat32m2_t sM11 = __riscv_vslideup_vx_f32m2(one,  vM11, s, vl);

                // newA = A + M * sA
                // [vA0] + [vM00 vM01] [sA0]
                // [vA1]   [vM10 vM11] [sA1]
                vfloat32m2_t newA0 = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(vA0, vM00, sA0, vl), vM01, sA1, vl);
                vfloat32m2_t newA1 = __riscv_vfmacc_vv_f32m2(__riscv_vfmacc_vv_f32m2(vA1, vM10, sA0, vl), vM11, sA1, vl);

                // newM00 = vM00*sM00 + vM01*sM10
                // newM01 = vM00*sM01 + vM01*sM11
                // newM10 = vM10*sM00 + vM11*sM10
                // newM11 = vM10*sM01 + vM11*sM11
                vfloat32m2_t newM00 = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(vM00, sM00, vl), vM01, sM10, vl);
                vfloat32m2_t newM01 = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(vM00, sM01, vl), vM01, sM11, vl);
                vfloat32m2_t newM10 = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(vM10, sM00, vl), vM11, sM10, vl);
                vfloat32m2_t newM11 = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(vM10, sM01, vl),vM11, sM11, vl);

                vA0 = newA0; vA1 = newA1;
                vM00 = newM00; vM01 = newM01;
                vM10 = newM10; vM11 = newM11;
            }
            // result = A + M * prev
            // result[0] = A0 + M00*prev0 + M01*prev1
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
#else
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

real_t s323_tuned(struct args_t * func_args)
{
    initialise_arrays("s323");
    BENCH_START(func_args);
#ifndef LADDER
//    recurrences
//    coupled recurrence
//    b[i] = b[i-1] + c[i] * (d[i]+e[i]);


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

            //vsum = c[i]*(d[i]+e[i])
            vfloat32m4_t vsum = __riscv_vfadd_vv_f32m4(vd, ve, vl);
            vsum = __riscv_vfmul_vv_f32m4(vc, vsum, vl);

            //prefix scan: b[i] = b[i-1] + vsum[i]
            for(size_t s = 1; s < vl; s *= 2){
                vfloat32m4_t zero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                vfloat32m4_t slid = __riscv_vslideup_vx_f32m4(zero, vsum, s, vl);
                vsum = __riscv_vfadd_vv_f32m4(vsum, slid, vl);
            }

            //套用初始條件: vb[i] = vsum[i] + prev
            vfloat32m4_t vb_result = __riscv_vfadd_vf_f32m4(vsum, prev, vl);

            //a[i] = b[i-1] + c[i]*d[i]
            //b[i-1] = vb_result 右移一格，最左補 prev
            vfloat32m4_t vb_prev  = __riscv_vfmv_v_f_f32m4(prev, vl);
            vfloat32m4_t vb_shift = __riscv_vslideup_vx_f32m4(vb_prev, vb_result, 1, vl);
            vfloat32m4_t va_result = __riscv_vfmacc_vv_f32m4(vb_shift, vc, vd, vl);

            //寫回
            __riscv_vse32_v_f32m4(ptr_b, vb_result, vl);
            __riscv_vse32_v_f32m4(ptr_a, va_result, vl);

            //更新 prev
            vfloat32m4_t vlast = __riscv_vslidedown_vx_f32m4(vb_result, vl - 1, vl);
            prev = __riscv_vfmv_f_s_f32m4_f32(vlast);

            ptr_a += vl; ptr_b += vl; ptr_c += vl;
            ptr_d += vl; ptr_e += vl;
            avl   -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

real_t s331_tuned(struct args_t * func_args)
{
    initialise_arrays("s331");
    BENCH_START(func_args);
#ifndef LADDER
//    search loops
//    if to last-1


    int j;
    real_t chksum;
    for (int nl = 0; nl < iterations; nl++) {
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
#else
    int j;
    real_t chksum;
    for (int nl = 0; nl < iterations; nl++) {
        j = -1;
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] < (real_t)0.) {
                j = i;
            }
        }
        chksum = (real_t) j;
        dummy(a, b, c, d, e, aa, bb, cc, chksum);
    }

    BENCH_STOP(func_args);
    return j+1;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s331");
}

real_t s332_tuned(struct args_t * func_args)
{
    initialise_arrays("s332");
    BENCH_START(func_args);
#ifndef LADDER
//    search loops
//    first value greater than threshold

    int t = *(int*)func_args->arg_info;


    int index;
    real_t value;
    real_t chksum;
    for (int nl = 0; nl < iterations; nl++) {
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
#else
    int t = *(int*)func_args->arg_info;


    int index;
    real_t value;
    real_t chksum;
    for (int nl = 0; nl < iterations; nl++) {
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

    BENCH_STOP(func_args);
    return value;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s332");
}

// %3.4

real_t s341_tuned(struct args_t * func_args)
{
    initialise_arrays("s341");
    BENCH_START(func_args);
#ifndef LADDER
//    packing
//    pack positive values
//    not vectorizable, value of j in unknown at each iteration


    for(int nl=0;nl<iterations;nl++){
        int j = 0;
        int i = 0;
        while(i<LEN_1D){
            // set vector length
            size_t vl = __riscv_vsetvl_e32m8((size_t)(LEN_1D - i));

            // load b[i .. i+vl-1]
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);

            // create mask for vb > 0.0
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
#else
    int j;
    for (int nl = 0; nl < iterations; nl++) {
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

real_t s342_tuned(struct args_t * func_args)
{
    initialise_arrays("s342");
    BENCH_START(func_args);
#ifndef LADDER
//    packing
//    unpacking
//    not vectorizable, value of j in unknown at each iteration


    for (int nl = 0; nl < iterations; nl++) {
        int j = 0;
        size_t i = 0;

        while(i<LEN_1D){
            size_t vl = __riscv_vsetvl_e32m8(LEN_1D - i);

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);

            vbool4_t mask = __riscv_vmfgt_vf_f32m8_b4(va, 0.0f, vl);

            size_t k = __riscv_vcpop_m_b4(mask, vl);

            vuint32m8_t vzero = __riscv_vmv_v_x_u32m8(0, vl);
            vuint32m8_t vone = __riscv_vmv_v_x_u32m8(1, vl);
            vuint32m8_t prefix = __riscv_vmerge_vvm_u32m8(vzero, vone, mask, vl);

            for(size_t step = 1; step < vl; step<<=1){
                // shifted = prefix shifted up by 'step'
                vuint32m8_t shifted = __riscv_vslideup_vx_u32m8(vzero, prefix, step, vl);
                // lane ids: [0,1,2,...]
                vuint32m8_t vid = __riscv_vid_v_u32m8(vl);
                // active only for lanes >= step
                vbool4_t active = __riscv_vmsgeu_vx_u32m8_b4(vid, step, vl);
                // prefix[lane] += shifted[lane] for lane >= step
                prefix = __riscv_vadd_vv_u32m8_m(active, prefix, shifted, vl);
            }
            // rank = prefix - 1
            vuint32m8_t rank = __riscv_vsub_vx_u32m8(prefix, 1, vl);
            // raw idx = j + rank
            vuint32m8_t raw_idx = __riscv_vadd_vx_u32m8(rank, j, vl);

            // false lanes use safe index 0
            vuint32m8_t idx = __riscv_vmerge_vvm_u32m8(vzero, raw_idx, mask, vl);

            vuint32m8_t offset = __riscv_vsll_vx_u32m8(idx, 2, vl);
            vfloat32m8_t vb = __riscv_vluxei32_v_f32m8(&b[0], offset, vl);

            vfloat32m8_t vout =__riscv_vmerge_vvm_f32m8(va, vb, mask, vl);

            __riscv_vse32_v_f32m8(&a[i], vout, vl);

            j += (int)k;
            i += vl;

        }
        
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    
#else
    int j = 0;
    for (int nl = 0; nl < iterations; nl++) {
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

real_t s343_tuned(struct args_t * func_args)
{
    initialise_arrays("s343");
    BENCH_START(func_args);
#ifndef LADDER
//    packing
//    pack 2-d array into one dimension
//    not vectorizable, value of k in unknown at each iteration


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
#else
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

real_t s351_tuned(struct args_t * func_args)
{
    initialise_arrays("s351");
    BENCH_START(func_args);
#ifndef LADDER
//    loop rerolling
//    unrolled saxpy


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
#else
    real_t alpha = c[0];
    for (int nl = 0; nl < 8*iterations; nl++) {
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
    BENCH_STOP(func_args);
    return calc_checksum("s351");
}

real_t s1351_tuned(struct args_t * func_args)
{
    initialise_arrays("s1351");
    BENCH_START(func_args);
#ifndef LADDER
//    induction pointer recognition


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
#else
    for (int nl = 0; nl < 8*iterations; nl++) {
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

real_t s352_tuned(struct args_t * func_args)
{
    initialise_arrays("s352");
    BENCH_START(func_args);
#ifndef LADDER
//    loop rerolling
//    unrolled dot product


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
#else
    real_t dot;
    for (int nl = 0; nl < 8*iterations; nl++) {
        dot = (real_t)0.;
        for (int i = 0; i < LEN_1D; i += 5) {
            dot = dot + a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2]
                * b[i + 2] + a[i + 3] * b[i + 3] + a[i + 4] * b[i + 4];
        }
        dummy(a, b, c, d, e, aa, bb, cc, dot);
    }

    BENCH_STOP(func_args);
    return dot;
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s352");
}

// %3.5

//int s353(int* __restrict__ ip)
real_t s353_tuned(struct args_t * func_args)
{
    initialise_arrays("s353");
    BENCH_START(func_args);
#ifndef LADDER
//    loop rerolling
//    unrolled sparse saxpy
//    gather is required

    int * __restrict__ ip = func_args->arg_info;


    real_t alpha = c[0];
    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        int    *ptr_ip = &ip[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, vl);
            // load integer indices, convert to byte offsets (* sizeof(real_t))
            vuint32m8_t vindex = __riscv_vle32_v_u32m8((uint32_t *)ptr_ip, vl);
            vindex = __riscv_vsll_vx_u32m8(vindex, 2, vl);
            // gather from b
            vfloat32m8_t vb = __riscv_vloxei32_v_f32m8(b, vindex, vl);
            va = __riscv_vfmacc_vf_f32m8(va, alpha, vb, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a  += vl;
            ptr_ip += vl;
            avl    -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    int * __restrict__ ip = func_args->arg_info;


    real_t alpha = c[0];
    for (int nl = 0; nl < iterations; nl++) {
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
    BENCH_STOP(func_args);
    return calc_checksum("s353");
}

// **********************************************************
//                                *
//             LANGUAGE COMPLETENESS            *
//                                *
// **********************************************************

// %4.1
// %4.2

real_t s421_tuned(struct args_t * func_args)
{
    initialise_arrays("s421");
    BENCH_START(func_args);
#ifndef LADDER
//    storage classes and equivalencing
//    equivalence- no overlap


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
#else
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

real_t s1421_tuned(struct args_t * func_args)
{
    initialise_arrays("s1421");
    BENCH_START(func_args);
#ifndef LADDER
//    storage classes and equivalencing
//    equivalence- no overlap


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
#else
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

real_t s422_tuned(struct args_t * func_args)
{
    initialise_arrays("s422");
    BENCH_START(func_args);
#ifndef LADDER
//    storage classes and equivalencing
//    common and equivalence statement
//    anti-dependence, threshold of 4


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
#else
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

real_t s423_tuned(struct args_t * func_args)
{
    initialise_arrays("s423");
    BENCH_START(func_args);
#ifndef LADDER
//    storage classes and equivalencing
//    common and equivalenced variables - with anti-dependence

    // do this again here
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
#else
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

real_t s424_tuned(struct args_t * func_args)
{
    initialise_arrays("s424");
    BENCH_START(func_args);
#ifndef LADDER
//    storage classes and equivalencing
//    common and equivalenced variables - overlap
//    vectorizeable in strips of 64 or less

//    For VLEN=1024, Clang achieves less instruction count than intrinsic version.
//    Reason: Clang knows VLEN=1024 and uses LMUL=2 to get vl=64 without extra instructions.

    // do this again here
    int vl = 63;
    xx = flat_2d_array + vl;


    for (int nl = 0; nl < BENCH_ITERS(1, 4); nl++) {
        size_t avl = LEN_1D -1;
        real_t *ptr_xx = xx + 1;
        real_t *ptr_f2da = flat_2d_array;
        real_t *ptr_a = a;
        while (avl > 0) {
            // assume VLEN = 128 bits, so max vl = 32 for float32
            size_t mvl = __riscv_vsetvl_e32m8(avl);
            mvl = mvl > 64 ? 64 : mvl; // limit vl to 64 (2048 bits)
            //size_t mask = -(mvl <= 64);
            //mvl = (mvl & mask) | (64 & ~mask);  // branchless limit to 64 (still compiled to a branch)
            vfloat32m8_t vf2da = __riscv_vle32_v_f32m8(ptr_f2da, mvl);
            vfloat32m8_t va = __riscv_vle32_v_f32m8(ptr_a, mvl);
            vfloat32m8_t vresult = __riscv_vfadd_vv_f32m8(vf2da, va, mvl);
            __riscv_vse32_v_f32m8(ptr_xx, vresult, mvl);
            ptr_xx += mvl;
            ptr_f2da += mvl;
            ptr_a += mvl;
            avl -= mvl;
        }
        
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }
#else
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

real_t s431_tuned(struct args_t * func_args)
{
    initialise_arrays("s431");
    BENCH_START(func_args);
#ifndef LADDER
//    parameters
//    parameter statement
//    k = 2*1-2 = 0, so a[i+k] = a[i]: no loop-carried dependence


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
#else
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

real_t s441_tuned(struct args_t * func_args)
{
    initialise_arrays("s441");
    BENCH_START(func_args);
#ifndef LADDER
//    non-logical if's
//    arithmetic if


    for (int nl = 0; nl < iterations; nl++) {
        size_t n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        vfloat32m8_t avec, bvec, cvec, dvec, temp;
        vbool4_t mask1, mask2, mask3;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            mask1 = __riscv_vmflt_vf_f32m8_b4(dvec, 0., vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);
            __riscv_vse32_v_f32m8_m(mask1, ptr_a, temp, vl);
            mask2 = __riscv_vmfeq_vf_f32m8_b4(dvec, 0., vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, bvec, bvec, vl);
            __riscv_vse32_v_f32m8_m(mask2, ptr_a, temp, vl);
            mask3 = __riscv_vmfgt_vf_f32m8_b4(dvec, 0., vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, cvec, cvec, vl);
            __riscv_vse32_v_f32m8_m(mask3, ptr_a, temp, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < iterations; nl++) {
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

real_t s442_tuned(struct args_t * func_args)
{
    initialise_arrays("s442");
    BENCH_START(func_args);
#ifndef LADDER
//    non-logical if's
//    computed goto


    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        size_t n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        float *ptr_e = e;
        int *ptr_indx = indx;
        vfloat32m8_t avec, bvec, cvec, dvec, evec, temp;
        vint32m8_t ivec;
        vbool4_t mask;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl, ptr_e += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            evec = __riscv_vle32_v_f32m8(ptr_e, vl);
            ivec = __riscv_vle32_v_i32m8(ptr_indx, vl);
            mask = __riscv_vmseq_vx_i32m8_b4(ivec, 1, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, bvec, bvec, vl);
            __riscv_vse32_v_f32m8_m(mask, ptr_a, temp, vl);
            mask = __riscv_vmseq_vx_i32m8_b4(ivec, 2, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, cvec, cvec, vl);
            __riscv_vse32_v_f32m8_m(mask, ptr_a, temp, vl);
            mask = __riscv_vmseq_vx_i32m8_b4(ivec, 3, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, dvec, dvec, vl);
            __riscv_vse32_v_f32m8_m(mask, ptr_a, temp, vl);
            mask = __riscv_vmseq_vx_i32m8_b4(ivec, 4, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, evec, evec, vl);
            __riscv_vse32_v_f32m8_m(mask, ptr_a, temp, vl);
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
    BENCH_STOP(func_args);
    return calc_checksum("s442");
}

// %4.4

real_t s443_tuned(struct args_t * func_args)
{
    initialise_arrays("s443");
    BENCH_START(func_args);
#ifndef LADDER
//    non-logical if's
//    arithmetic if


    for (int nl = 0; nl < 2*iterations; nl++) {
        size_t n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        vfloat32m8_t avec, bvec, cvec, dvec, temp;
        vbool4_t mask1, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            mask1 = __riscv_vmfle_vf_f32m8_b4(dvec, 0, vl);
            mask2 = __riscv_vmnot_m_b4(mask1, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);
            __riscv_vse32_v_f32m8_m(mask1, ptr_a, temp, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, bvec, bvec, vl);
            __riscv_vse32_v_f32m8_m(mask2, ptr_a, temp, vl);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < 2*iterations; nl++) {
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

real_t s451_tuned(struct args_t * func_args)
{
    initialise_arrays("s451");
    BENCH_START(func_args);
#ifndef LADDER
//    intrinsic functions
//    intrinsics
//    Vector realization needs a vector math library (glibc libmvec has no RVV support; SLEEF does).
//    Guarded by USE_SLEEF: build with -DUSE_SLEEF -fveclib=SLEEF and link SLEEF's RVV kernels
//    (Sleef_sinfx/cosfx_u10rvvm2). Default build is portable scalar libm. Verified on spike: SLEEF u10 (1 ULP)
//    matches scalar libm within relaxed-FP tolerance; tail (vl<vlmax) handled correctly.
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
#else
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

real_t s452_tuned(struct args_t * func_args)
{
    initialise_arrays("s452");
    BENCH_START(func_args);
#ifndef LADDER
//    intrinsic functions
//    seq function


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

            // generate (real_t)(i+1) = [base+1, base+2, ..., base+vl]
            vuint32m8_t vid = __riscv_vid_v_u32m8(vl);
            vid = __riscv_vadd_vx_u32m8(vid, base + 1, vl);
            vfloat32m8_t vi = __riscv_vfcvt_f_xu_v_f32m8(vid, vl);

            // a[i] = b[i] + c[i] * (i+1)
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
#else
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

real_t s453_tuned(struct args_t * func_args)
{
    initialise_arrays("s453");
    BENCH_START(func_args);
#ifndef LADDER
//    induction varibale recognition


    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t avl    = LEN_1D;
        real_t *ptr_a = &a[0];
        real_t *ptr_b = &b[0];
        uint32_t base = 0;

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(ptr_b, vl);

            // s = 2*(i+1), generate [2*(base+1), 2*(base+2), ...]
            vuint32m8_t vid = __riscv_vid_v_u32m8(vl);
            vid = __riscv_vadd_vx_u32m8(vid, base + 1, vl);
            vid = __riscv_vsll_vx_u32m8(vid, 1, vl);
            vfloat32m8_t vs = __riscv_vfcvt_f_xu_v_f32m8(vid, vl);

            // a[i] = s * b[i]
            vfloat32m8_t va = __riscv_vfmul_vv_f32m8(vs, vb, vl);
            __riscv_vse32_v_f32m8(ptr_a, va, vl);

            ptr_a += vl;
            ptr_b += vl;
            base  += vl;
            avl   -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
#if XFORM_STAGE >= 1
    real_t s;


    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        /* induction_substitution: s = 2*(i+1) */
        for (int i = 0; i < LEN_1D; i++) a[i] = (real_t)(2.0*(i+1)) * b[i];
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

int s471s_tuned(void)
{
// --  dummy subroutine call made in s471
    return 0;
}

real_t s471_tuned(struct args_t * func_args){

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

            // x[i] = b[i] + d[i] * d[i]
            vfloat32m8_t vx = __riscv_vfmacc_vv_f32m8(vb, vd, vd, vl);
            __riscv_vse32_v_f32m8(ptr_x, vx, vl);

            // b[i] = c[i] + d[i] * e[i]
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

real_t s481_tuned(struct args_t * func_args)
{
    initialise_arrays("s481");
    BENCH_START(func_args);
#ifndef LADDER
//    non-local goto's
//    stop statement


    for (int nl = 0; nl < iterations; nl++) {
        size_t n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c;
        float *ptr_d = d;
        vfloat32m8_t avec, bvec, cvec, dvec, temp;
        vbool4_t mask, mask2;
        for (size_t vl; n > 0; n -= vl, ptr_a += vl, ptr_b += vl, ptr_c += vl, ptr_d += vl) {
            vl = __riscv_vsetvl_e32m8(n);
            avec = __riscv_vle32_v_f32m8(ptr_a, vl);
            bvec = __riscv_vle32_v_f32m8(ptr_b, vl);
            cvec = __riscv_vle32_v_f32m8(ptr_c, vl);
            dvec = __riscv_vle32_v_f32m8(ptr_d, vl);
            mask = __riscv_vmflt_vf_f32m8_b4(dvec, 0, vl);
            mask2 = __riscv_vmsbf_m_b4(mask, vl);
            temp = __riscv_vfmacc_vv_f32m8(avec, bvec, cvec, vl);
            __riscv_vse32_v_f32m8_m(mask2, ptr_a, temp, vl);
            if (__riscv_vcpop_m_b4(mask, vl)) {
                exit (0);
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (d[i] < (real_t)0.) {
                exit (0);
            }
            a[i] += b[i] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s481");
}

// %4.8

// %4.8
real_t s482_tuned(struct args_t * func_args)
{
    initialise_arrays("s482");
    BENCH_START(func_args);
#ifndef LADDER
//    non-local goto's
//    other loop exit with code before exit


    for (int nl = 0; nl < iterations; nl++) {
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
#else
    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += b[i] * c[i];
            if (c[i] > b[i]) break;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#endif
    BENCH_STOP(func_args);
    return calc_checksum("s482");
}

// %4.9

//int s491(int* __restrict__ ip)
real_t s491_tuned(struct args_t * func_args)
{
    initialise_arrays("s491");
    BENCH_START(func_args);
#ifndef LADDER
//    vector semantics
//    indirect addressing on lhs, store in sequence
//    scatter is required

    int * __restrict__ ip = func_args->arg_info;
    

    for(int nl=0;nl<iterations;nl++){
        int i = 0;
        while(i<LEN_1D){
            size_t vl = __riscv_vsetvl_e32m8((size_t)(LEN_1D - i));

            // load b[i .. i+vl-1]
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            // load c[i .. i+vl-1]
            vfloat32m8_t vc = __riscv_vle32_v_f32m8(&c[i], vl);
            // load d[i .. i+vl-1]
            vfloat32m8_t vd = __riscv_vle32_v_f32m8(&d[i], vl);

            //load ip[i .. i+vl-1]
            vuint32m8_t ip_vec = __riscv_vle32_v_u32m8((const uint32_t*)&ip[i], vl);
            // byte_offset 
            vuint32m8_t off = __riscv_vsll_vx_u32m8(ip_vec, 2, vl); // multiply by 4 to get byte offset

            //fma
            vfloat32m8_t result = __riscv_vfmacc_vv_f32m8(vb, vc, vd, vl);

            //scatter store result to a[ip[i .. i+vl-1]]
            __riscv_vsuxei32_v_f32m8(&a[0], off, result, vl);

            i += vl;
        }
    }
#else
    int * __restrict__ ip = func_args->arg_info;


    for (int nl = 0; nl < iterations; nl++) {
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

//int s4112(int* __restrict__ ip, real_t s)
real_t s4112_tuned(struct args_t * func_args)
{
    initialise_arrays("s4112");
    BENCH_START(func_args);
#ifndef LADDER
//    indirect addressing
//    sparse saxpy
//    gather is required

    struct{int * __restrict__ a;real_t b;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    real_t s = x->b;


    for (int nl = 0; nl < iterations; nl++) {
        size_t i = 0;
        while(i < LEN_1D){
            size_t vl = __riscv_vsetvl_e32m8(LEN_1D - i);

            // load ip[i .. i+vl-1]
            vuint32m8_t vidx = __riscv_vle32_v_u32m8((const uint32_t*)&ip[i], vl);

            vidx = __riscv_vsll_vx_u32m8(vidx, 2, vl); // multiply by 4 to get byte offset

            vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);

            vfloat32m8_t vb = __riscv_vluxei32_v_f32m8((const float*)b, vidx, vl);

            va = __riscv_vfmacc_vf_f32m8(va, s, vb, vl);

            __riscv_vse32_v_f32m8(&a[i], va, vl);

            i += vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    struct{int * __restrict__ a;real_t b;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    real_t s = x->b;


    for (int nl = 0; nl < iterations; nl++) {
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

//int s4113(int* __restrict__ ip)
real_t s4113_tuned(struct args_t * func_args)
{
    initialise_arrays("s4113");
    BENCH_START(func_args);
#ifndef LADDER
//    indirect addressing
//    indirect addressing on rhs and lhs
//    gather and scatter is required

    int * __restrict__ ip = func_args->arg_info;


    for (int nl = 0; nl < iterations; nl++) {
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
#else
    int * __restrict__ ip = func_args->arg_info;


    for (int nl = 0; nl < iterations; nl++) {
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

//int s4114(int* ip, int n1)
real_t s4114_tuned(struct args_t * func_args)
{
    initialise_arrays("s4114");
    BENCH_START(func_args);
#ifndef LADDER
//    indirect addressing
//    mix indirect addressing with variable lower and upper bounds
//    gather is required

    struct{int * __restrict__ a;int b;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    int n1 = x->b;



    int k;
    for (int nl = 0; nl < iterations; nl++) {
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
#else
    struct{int * __restrict__ a;int b;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    int n1 = x->b;


    int k;
    for (int nl = 0; nl < iterations; nl++) {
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

//int s4115(int* __restrict__ ip)
real_t s4115_tuned(struct args_t * func_args)
{
    initialise_arrays("s4115");
    BENCH_START(func_args);
#ifndef LADDER
//    indirect addressing
//    sparse dot product
//    gather is required

    int * __restrict__ ip = func_args->arg_info;


    real_t sum = 0.0f;
    for (int nl = 0; nl < iterations; nl++) {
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
#else
    int * __restrict__ ip = func_args->arg_info;


    real_t sum;
    for (int nl = 0; nl < iterations; nl++) {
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

//int s4116(int* __restrict__ ip, int j, int inc)
real_t s4116_tuned(struct args_t * func_args)
{
    initialise_arrays("s4116");
    BENCH_START(func_args);
#ifndef LADDER
//    indirect addressing
//    more complicated sparse sdot
//    gather is required

    struct{int * __restrict__ a;int b;int c;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    int j = x->b;
    int inc = x->c;


    real_t sum = 0.0f;
    real_t *row = aa[j-1];

    for (int nl = 0; nl < 100*iterations; nl++) {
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
#else
    struct{int * __restrict__ a;int b;int c;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    int j = x->b;
    int inc = x->c;


    real_t sum;
    int off;
    for (int nl = 0; nl < 100*iterations; nl++) {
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

real_t s4117_tuned(struct args_t * func_args)
{
    initialise_arrays("s4117");
    BENCH_START(func_args);
#ifndef LADDER
//    indirect addressing
//    seq function


    for (int nl = 0; nl < iterations; nl++) {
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
#else
    for (int nl = 0; nl < iterations; nl++) {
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

real_t f_tuned(real_t a, real_t b){
    return a*b;
}

real_t s4121_tuned(struct args_t * func_args)
{
    initialise_arrays("s4121");
    BENCH_START(func_args);
#ifndef LADDER
//    statement functions
//    elementwise multiplication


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
#else
#if XFORM_STAGE >= 1
    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) a[i] += b[i] * c[i];   /* inline f(b,c)=b*c */
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
    for (int nl = 0; nl < iterations; nl++) {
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

real_t va_tuned(struct args_t * func_args)
{
    initialise_arrays("va");
    BENCH_START(func_args);
#ifndef LADDER
//    control loops
//    vector assignment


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
#else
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

//int vag( int* __restrict__ ip)
real_t vag_tuned(struct args_t * func_args)
{
    initialise_arrays("vag");
    BENCH_START(func_args);
#ifndef LADDER
//    control loops
//    vector assignment, gather
//    gather is required

    int * __restrict__ ip = func_args->arg_info;


    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        size_t avl      = LEN_1D;
        real_t *ptr_a   = &a[0];
        int    *ptr_ip  = &ip[0];

        while (avl > 0) {
            size_t vl = __riscv_vsetvl_e32m8(avl);
            // load integer indices, convert to byte offsets (* sizeof(real_t))
            vuint32m8_t vindex = __riscv_vle32_v_u32m8((uint32_t *)ptr_ip, vl);
            vindex = __riscv_vsll_vx_u32m8(vindex, 2, vl);
            // gather from b
            vfloat32m8_t vb = __riscv_vloxei32_v_f32m8(b, vindex, vl);
            __riscv_vse32_v_f32m8(ptr_a, vb, vl);

            ptr_a  += vl;
            ptr_ip += vl;
            avl    -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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

//int vas( int* __restrict__ ip)
real_t vas_tuned(struct args_t * func_args)
{
    initialise_arrays("vas");
    BENCH_START(func_args);
#ifndef LADDER
//    control loops
//    vector assignment, scatter
//    scatter is required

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
#else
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

real_t vif_tuned(struct args_t * func_args)
{
    initialise_arrays("vif");
    BENCH_START(func_args);
#ifndef LADDER
//    control loops
//    vector if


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
#else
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

real_t vpv_tuned(struct args_t * func_args)
{
    initialise_arrays("vpv");
    BENCH_START(func_args);
#ifndef LADDER
//    control loops
//    vector plus vector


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
#else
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

real_t vtv_tuned(struct args_t * func_args)
{
    initialise_arrays("vtv");
    BENCH_START(func_args);
#ifndef LADDER
//    control loops
//    vector times vector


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
#else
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

real_t vpvtv_tuned(struct args_t * func_args)
{
    initialise_arrays("vpvtv");
    BENCH_START(func_args);
#ifndef LADDER
//    control loops
//    vector plus vector times vector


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
#else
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

//real_t vpvts( real_t s)
real_t vpvts_tuned(struct args_t * func_args)
{
    initialise_arrays("vpvts");
    BENCH_START(func_args);
#ifndef LADDER
//    control loops
//    vector plus vector times scalar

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
#else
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

real_t vpvpv_tuned(struct args_t * func_args)
{
    initialise_arrays("vpvpv");
    BENCH_START(func_args);
#ifndef LADDER
//    control loops
//    vector plus vector plus vector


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
#else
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

real_t vtvtv_tuned(struct args_t * func_args)
{
    initialise_arrays("vtvtv");
    BENCH_START(func_args);
#ifndef LADDER
//    control loops
//    vector times vector times vector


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
#else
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

real_t vsumr_tuned(struct args_t * func_args)
{
    initialise_arrays("vsumr");
    BENCH_START(func_args);
#ifndef LADDER
//    control loops
//    vector sum reduction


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
#else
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

real_t vdotr_tuned(struct args_t * func_args)
{
    initialise_arrays("vdotr");
    BENCH_START(func_args);
#ifndef LADDER
//    control loops
//    vector dot product reduction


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
#else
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

real_t vbor_tuned(struct args_t * func_args)
{
    initialise_arrays("vbor");
    BENCH_START(func_args);
#ifndef LADDER
//    control loops
//    basic operations rates, isolate arithmetic from memory traffic
//    all combinations of three, 59 flops for 6 loads and 1 store.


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

            // new a1 = a*b*c + a*b*d + a*b*e + a*b*f + a*c*d + a*c*e + a*c*f + a*d*e + a*d*f + a*e*f
            vfloat32m2_t tmp  = __riscv_vfmul_vv_f32m2(va1, vb1, vl);
            vfloat32m2_t na1  = __riscv_vfmul_vv_f32m2(tmp, vc1, vl);
            na1 = __riscv_vfmacc_vv_f32m2(na1, tmp, vd1, vl);
            na1 = __riscv_vfmacc_vv_f32m2(na1, tmp, ve1, vl);
            na1 = __riscv_vfmacc_vv_f32m2(na1, tmp, vf1, vl);
            tmp = __riscv_vfmul_vv_f32m2(va1, vc1, vl);
            na1 = __riscv_vfmacc_vv_f32m2(na1, tmp, vd1, vl);
            na1 = __riscv_vfmacc_vv_f32m2(na1, tmp, ve1, vl);
            na1 = __riscv_vfmacc_vv_f32m2(na1, tmp, vf1, vl);
            tmp = __riscv_vfmul_vv_f32m2(va1, vd1, vl);
            na1 = __riscv_vfmacc_vv_f32m2(na1, tmp, ve1, vl);
            na1 = __riscv_vfmacc_vv_f32m2(na1, tmp, vf1, vl);
            tmp = __riscv_vfmul_vv_f32m2(va1, ve1, vl);
            na1 = __riscv_vfmacc_vv_f32m2(na1, tmp, vf1, vl);

            // new b1 = b*c*d + b*c*e + b*c*f + b*d*e + b*d*f + b*e*f
            tmp = __riscv_vfmul_vv_f32m2(vb1, vc1, vl);
            vfloat32m2_t nb1  = __riscv_vfmul_vv_f32m2(tmp, vd1, vl);
            nb1 = __riscv_vfmacc_vv_f32m2(nb1, tmp, ve1, vl);
            nb1 = __riscv_vfmacc_vv_f32m2(nb1, tmp, vf1, vl);
            tmp = __riscv_vfmul_vv_f32m2(vb1, vd1, vl);
            nb1 = __riscv_vfmacc_vv_f32m2(nb1, tmp, ve1, vl);
            nb1 = __riscv_vfmacc_vv_f32m2(nb1, tmp, vf1, vl);
            tmp = __riscv_vfmul_vv_f32m2(vb1, ve1, vl);
            nb1 = __riscv_vfmacc_vv_f32m2(nb1, tmp, vf1, vl);

            // new c1 = c*d*e + c*d*f + c*e*f
            tmp = __riscv_vfmul_vv_f32m2(vc1, vd1, vl);
            vfloat32m2_t nc1  = __riscv_vfmul_vv_f32m2(tmp, ve1, vl);
            nc1 = __riscv_vfmacc_vv_f32m2(nc1, tmp, vf1, vl);
            tmp = __riscv_vfmul_vv_f32m2(vc1, ve1, vl);
            nc1 = __riscv_vfmacc_vv_f32m2(nc1, tmp, vf1, vl);

            // new d1 = d*e*f
            vfloat32m2_t nd1  = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(vd1, ve1, vl), vf1, vl);

            // x = na1 * nb1 * nc1 * nd1
            vfloat32m2_t vx = __riscv_vfmul_vv_f32m2(__riscv_vfmul_vv_f32m2(
                                    __riscv_vfmul_vv_f32m2(na1, nb1, vl), nc1, vl), nd1, vl);
            __riscv_vse32_v_f32m2(ptr_x, vx, vl);

            ptr_a += vl; ptr_b += vl; ptr_c += vl;
            ptr_d += vl; ptr_e += vl; ptr_f += vl;
            ptr_x += vl;
            avl   -= vl;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }
#else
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
