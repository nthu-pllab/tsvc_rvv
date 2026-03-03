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