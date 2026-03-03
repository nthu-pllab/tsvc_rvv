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