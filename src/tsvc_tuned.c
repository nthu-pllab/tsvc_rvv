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