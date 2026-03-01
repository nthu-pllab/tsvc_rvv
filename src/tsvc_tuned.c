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
    gettimeofday(&func_args->t1, NULL);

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

    gettimeofday(&func_args->t2, NULL);
    return calc_checksum("s000");

}
