#include "common.h"
#include "array_defs.h"

#ifdef __riscv_vector
#include <riscv_vector.h>
#endif

real_t s000_tuned(struct args_t *func_args)
{

//    linear dependence testing
//    no dependence - vectorizable (RVV tuned)

    initialise_arrays("s000");
    BENCH_START(func_args);

    for (int nl = 0; nl < 2*iterations; nl++) {
        int i = 0;
        int n = LEN_1D;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8(n - i);
            vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
            vfloat32m8_t va = __riscv_vfadd_vf_f32m8(vb, 1.0f, vl);
            __riscv_vse32_v_f32m8(&a[i], va, vl);
            i += vl;
        }
        dummy((real_t*)a, (real_t*)b, (real_t*)c, (real_t*)d, (real_t*)e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum("s000");

}

real_t s121_tuned(struct args_t * func_args)
{

//    induction variable recognition
//    loop with possible ambiguity because of scalar store

    initialise_arrays("s121");
    BENCH_START(func_args);

    for (int nl = 0; nl < 3*iterations; nl++) {
        size_t n = LEN_1D;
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

    BENCH_STOP(func_args);
    return calc_checksum("s121");
}

real_t s161_tuned(struct args_t * func_args)
{

//    control flow
//    tests for recognition of loop independent dependences
//    between statements in mutually exclusive regions.

    initialise_arrays("s161");
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations/2; nl++) {
        size_t n = LEN_1D;
        float *ptr_a = a;
        float *ptr_b = b;
        float *ptr_c = c + 1;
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

    BENCH_STOP(func_args);
    return calc_checksum("s161");
}

real_t s221_tuned(struct args_t * func_args)
{

//    loop distribution
//    loop that is partially recursive

    initialise_arrays("s221");
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations/2; nl++) {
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

    BENCH_STOP(func_args);
    return calc_checksum("s221");
}

real_t s281_tuned(struct args_t * func_args)
{

//    crossing thresholds
//    index set splitting
//    reverse data access

    initialise_arrays("s281");
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum("s281");
}

real_t s293_tuned(struct args_t * func_args)
{

//    loop peeling
//    a(i)=a(0) with actual dependence cycle, loop is vectorizable

    initialise_arrays("s293");
    BENCH_START(func_args);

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
    
    BENCH_STOP(func_args);
    return calc_checksum("s293");
}

real_t s331_tuned(struct args_t * func_args)
{

//    search loops
//    if to last-1

    initialise_arrays("s331");
    BENCH_START(func_args);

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
}