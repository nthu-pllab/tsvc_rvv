
/*
 * This is an executable test containing a number of loops to measure
 * the performance of a compiler. Arrays' length is LEN_1D by default
 * and if you want a different array length, you should replace every
 * LEN_1D by your desired number which must be a multiple of 40. If you
 * want to increase the number of loop calls to have a longer run time
 * you have to manipulate the constant value iterations. There is a dummy
 * function called in each loop to make all computations appear required.
 * The time to execute this function is included in the time measurement
 * for the output but it is neglectable.
 *
 *  The output includes three columns:
 *    Loop:        The name of the loop
 *    Time(Sec):     The time in seconds to run the loop
 *    Checksum:    The checksum calculated when the test has run
 *
 * In this version of the codelets arrays are static type.
 *
 * All functions/loops are taken from "TEST SUITE FOR VECTORIZING COMPILERS"
 * by David Callahan, Jack Dongarra and David Levine except those whose
 * functions' name have 4 digits.
 */

#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/time.h>

#include "common.h"
#include "array_defs.h"
#include "tsvc_tuned.h"

// array definitions
__attribute__((aligned(ARRAY_ALIGNMENT))) real_t flat_2d_array[LEN_2D*LEN_2D];

__attribute__((aligned(ARRAY_ALIGNMENT))) real_t x[LEN_1D];

__attribute__((aligned(ARRAY_ALIGNMENT))) real_t a[LEN_1D],b[LEN_1D],c[LEN_1D],d[LEN_1D],e[LEN_1D],
                                   aa[LEN_2D][LEN_2D],bb[LEN_2D][LEN_2D],cc[LEN_2D][LEN_2D],tt[LEN_2D][LEN_2D];

__attribute__((aligned(ARRAY_ALIGNMENT))) int indx[LEN_1D];

real_t* __restrict__ xx;
real_t* yy;

// initial array values for random init_mode
real_t flat_2d_array_init[LEN_2D*LEN_2D];
real_t x_init[LEN_1D];
real_t a_init[LEN_1D],b_init[LEN_1D],c_init[LEN_1D],d_init[LEN_1D],e_init[LEN_1D],
       aa_init[LEN_2D][LEN_2D],bb_init[LEN_2D][LEN_2D],cc_init[LEN_2D][LEN_2D],tt_init[LEN_2D][LEN_2D];

// Array names for printing
char* array_names[] = {"flat_2d_array", "x", "a", "b", "c", "d", "e", "aa", "bb", "cc", "tt", "indx", "xx", "yy", "--"};

real_t s000(struct args_t * func_args)
{

//    linear dependence testing
//    no dependence - vectorizable

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = b[i] + 1;
        }
        dummy((real_t*)a, (real_t*)b, (real_t*)c, (real_t*)d, (real_t*)e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);

    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s000_tuned", LINEAR_DEPENDENCE|TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays(ARRAY_A);
    }
    
    return calc_checksum(__func__);
}

// %1.1
real_t s111(struct args_t * func_args)
{

//    linear dependence testing
//    no dependence - vectorizable

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 1; i < LEN_1D; i += 2) {
            a[i] = a[i - 1] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    ///*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s111_tuned", LINEAR_DEPENDENCE|TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays(ARRAY_A);
    }
    //*/
    return calc_checksum(__func__);
}

real_t s1111(struct args_t * func_args)
{

//    no dependence - vectorizable
//    jump in data access

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 0; i < LEN_1D/2; i++) {
            a[2*i] = c[i] * b[i] + d[i] * b[i] + c[i] * c[i] + d[i] * b[i] + d[i] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    ///*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s1111_tuned", LINEAR_DEPENDENCE|TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays(ARRAY_A);
    }
    //*/
    return calc_checksum(__func__);
}

// %1.1

real_t s112(struct args_t * func_args)
{

//    linear dependence testing
//    loop reversal

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(3, 1); nl++) {
        for (int i = LEN_1D - 2; i >= 0; i--) {
            a[i+1] = a[i] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

real_t s1112(struct args_t * func_args)
{

//    linear dependence testing
//    loop reversal

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(3, 1); nl++) {
        for (int i = LEN_1D - 1; i >= 0; i--) {
            a[i] = b[i] + (real_t) 1.;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.1

real_t s113(struct args_t * func_args)
{

//    linear dependence testing
//    a(i)=a(1) but no actual dependence cycle

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 1; i < LEN_1D; i++) {
            a[i] = a[0] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

real_t s1113(struct args_t * func_args)
{

//    linear dependence testing
//    one iteration dependency on a(LEN_1D/2) but still vectorizable

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 2*iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = a[LEN_1D/2] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.1

real_t s114(struct args_t * func_args)
{

//    linear dependence testing
//    transpose vectorization
//    Jump in data access - not vectorizable

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < i; j++) {
                aa[i][j] = aa[j][i] + bb[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.1

real_t s115(struct args_t * func_args)
{

//    linear dependence testing
//    triangular saxpy loop

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1000, LEN_2D); nl++) {
        for (int j = 0; j < LEN_2D; j++) {
            for (int i = j+1; i < LEN_2D; i++) {
                a[i] -= aa[j][i] * a[j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

real_t s1115(struct args_t * func_args)
{

//    linear dependence testing
//    triangular saxpy loop

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(100, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                aa[i][j] = aa[i][j]*cc[j][i] + bb[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.1

real_t s116(struct args_t * func_args)
{

//    linear dependence testing

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.1

real_t s118(struct args_t * func_args)
{

//    linear dependence testing
//    potential dot product recursion

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            for (int j = 0; j <= i - 1; j++) {
                a[i] += bb[j][i] * a[i-j-1];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.1

real_t s119(struct args_t * func_args)
{

//    linear dependence testing
//    no dependence - vectorizable

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            for (int j = 1; j < LEN_2D; j++) {
                aa[i][j] = aa[i-1][j-1] + bb[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

real_t s1119(struct args_t * func_args)
{

//    linear dependence testing
//    no dependence - vectorizable

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(200, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                aa[i][j] = aa[i-1][j] + bb[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.2

real_t s121(struct args_t * func_args)
{

//    induction variable recognition
//    loop with possible ambiguity because of scalar store

    initialise_arrays(__func__);
    BENCH_START(func_args);

    int j;
    for (int nl = 0; nl < 3*iterations; nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            j = i + 1;
            a[i] = a[j] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.2

real_t s122(struct args_t * func_args)
{

//    induction variable recognition
//    variable lower and upper bound, and stride
//    reverse data access and jump in data access

    struct{int a;int b;} * x = func_args->arg_info;
    int n1 = x->a;
    int n3 = x->b;

    initialise_arrays("s122");
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum("s122");
}

// %1.2

real_t s123(struct args_t * func_args)
{

//    induction variable recognition
//    induction variable under an if
//    not vectorizable, the condition cannot be speculated

    initialise_arrays("s123");
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum("s123");
}

// %1.2

real_t s124(struct args_t * func_args)
{

//    induction variable recognition
//    induction variable under both sides of if (same value)

    initialise_arrays("s124");
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum("s124");
}

// %1.2
real_t s125(struct args_t * func_args)
{

//    induction variable recognition
//    induction variable in two loops; collapsing possible

    initialise_arrays("s125");
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum("s125");
}

// %1.2
real_t s126(struct args_t * func_args)
{

//    induction variable recognition
//    induction variable in two loops; recurrence in inner loop

    initialise_arrays("s126");
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum("s126");
}

// %1.2

real_t s127(struct args_t * func_args)
{

//    induction variable recognition
//    induction variable with multiple increments

    initialise_arrays("s127");
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum("s127");
}

// %1.2

real_t s128(struct args_t * func_args)
{

//    induction variables
//    coupled induction variables
//    jump in data access

    initialise_arrays("s128");
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    ///*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s128_tuned", INDUCTION_VARIABLE|TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays(ARRAY_A | ARRAY_B);
    }
    //*/
    return calc_checksum("s128");
}

// %1.3

real_t s131(struct args_t * func_args)
{
//    global data flow analysis
//    forward substitution

    initialise_arrays("s131");
    BENCH_START(func_args);

    int m  = 1;
    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        for (int i = 0; i < LEN_1D - 1; i++) {
            a[i] = a[i + m] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum("s131");
}

// %1.3

real_t s132(struct args_t * func_args)
{
//    global data flow analysis
//    loop with multiple dimension ambiguous subscripts

    initialise_arrays("s132");
    BENCH_START(func_args);

    int m = 0;
    int j = m;
    int k = m+1;
    for (int nl = 0; nl < BENCH_ITERS(400, 1); nl++) {
        for (int i= 1; i < LEN_2D; i++) {
            aa[j][i] = aa[k][i-1] + b[i] * c[1];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum("s132");
}

// %1.4

real_t s141(struct args_t * func_args)
{

//    nonlinear dependence testing
//    walk a row in a symmetric packed array
//    element a(i,j) for (int j>i) stored in location j*(j-1)/2+i

    initialise_arrays("s141");
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum("s141");
}

// %1.5

void s151s(real_t a[LEN_1D], real_t b[LEN_1D],  int m)
{
    for (int i = 0; i < LEN_1D-1; i++) {
        a[i] = a[i + m] + b[i];
    }
}

real_t s151(struct args_t * func_args)
{

//    interprocedural data flow analysis
//    passing parameter information into a subroutine

    initialise_arrays("s151");
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(5, 1); nl++) {
        s151s(a, b,  1);
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum("s151");
}

// %1.5

void s152s(real_t a[LEN_1D], real_t b[LEN_1D], real_t c[LEN_1D], int i)
{
    a[i] += b[i] * c[i];
}

real_t s152(struct args_t * func_args)
{

//    interprocedural data flow analysis
//    collecting information from a subroutine

    initialise_arrays("s152");
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            b[i] = d[i] * e[i];
            s152s(a, b, c, i);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum("s152");
}

// %1.6

real_t s161(struct args_t * func_args)
{

//    control flow
//    tests for recognition of loop independent dependences
//    between statements in mutually exclusive regions.

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

real_t s1161(struct args_t * func_args)
{

//    control flow
//    tests for recognition of loop independent dependences
//    between statements in mutually exclusive regions.

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.6

//int s162(int k)
real_t s162(struct args_t * func_args)
{
//    control flow
//    deriving assertions

    int k = *(int*)func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations; nl++) {
        if (k > 0) {
            for (int i = 0; i < LEN_1D-1; i++) {
                a[i] = a[i + k] + b[i] * c[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.7

//int s171(int inc)
real_t s171(struct args_t * func_args)
{

//    symbolics
//    symbolic dependence tests

    int inc = *(int*)func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i * inc] += b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.7

//int s172( int n1, int n3)
real_t s172(struct args_t * func_args)
{
//    symbolics
//    vectorizable if n3 .ne. 0

    struct{int a;int b;} * x = func_args->arg_info;
    int n1 = x->a;
    int n3 = x->b;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations; nl++) {
        for (int i = n1-1; i < LEN_1D; i += n3) {
            a[i] += b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.7

real_t s173(struct args_t * func_args)
{
//    symbolics
//    expression in loop bounds and subscripts

    initialise_arrays(__func__);
    BENCH_START(func_args);

    int k = LEN_1D/2;
    for (int nl = 0; nl < 10*iterations; nl++) {
        for (int i = 0; i < LEN_1D/2; i++) {
            a[i+k] = a[i] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.7

//int s174(int M)
real_t s174(struct args_t * func_args)
{

//    symbolics
//    loop with subscript that may seem ambiguous

    int M = *(int*)func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 10*iterations; nl++) {
        for (int i = 0; i < M; i++) {
            a[i+M] = a[i] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.7

//int s175(int inc)
real_t s175(struct args_t * func_args)
{

//    symbolics
//    symbolic dependence tests

    int inc = *(int*)func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i += inc) {
            a[i] = a[i + inc] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// %1.7

real_t s176(struct args_t * func_args)
{

//    symbolics
//    convolution

    initialise_arrays(__func__);
    BENCH_START(func_args);

    int m = LEN_1D/16;
    for (int nl = 0; nl < BENCH_ITERS(4, LEN_1D); nl++) {
        for (int j = 0; j < (LEN_1D/16); j++) {
            for (int i = 0; i < m; i++) {
                a[i] += b[i+m-j-1] * c[j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    /*
    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s_tuned", |TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays();
    }
    */
    return calc_checksum(__func__);
}

// **********************************************************
// *                                *
// *            VECTORIZATION                *
// *                                *
// **********************************************************

// %2.1

real_t s211(struct args_t * func_args)
{

//    statement reordering
//    statement reordering allows vectorization

    initialise_arrays("s211");
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D-1; i++) {
            a[i] = b[i - 1] + c[i] * d[i];
            b[i] = b[i + 1] - e[i] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum("s211");
}

// %2.1

real_t s212(struct args_t * func_args)
{

//    statement reordering
//    dependency needing temporary

    initialise_arrays("s212");
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            a[i] *= c[i];
            b[i] += a[i + 1] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum("s212");
}

real_t s1213(struct args_t * func_args)
{

//    statement reordering
//    dependency needing temporary

    initialise_arrays("s1213");
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D-1; i++) {
            a[i] = b[i-1]+c[i];
            b[i] = a[i+1]*d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum("s1213");
}

// %2.2

real_t s221(struct args_t * func_args)
{

//    loop distribution
//    loop that is partially recursive

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 1; i < LEN_1D; i++) {
            a[i] += c[i] * d[i];
            b[i] = b[i - 1] + a[i] + d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s1221(struct args_t * func_args)
{

//    run-time symbolic resolution

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 4; i < LEN_1D; i++) {
            b[i] = b[i - 4] + a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.2

real_t s222(struct args_t * func_args)
{

//    loop distribution
//    partial loop vectorization, recurrence in middle
//    NOTE: restored to the ORIGINAL Fortran semantics. Maleki's C port (kept by TSVC_2) degraded the middle
//    statement to e[i]=e[i-1]*e[i-1] (disconnected from a,b): that made the a round-trip cancel exactly (a
//    no-op) and left the checksum (sum_a+sum_b) blind to the only written array. Original middle statement
//    b[i]=b[i-1]*b[i-1]*a[i] MUTATES b between the two a-statements, so a does NOT cancel; it is a genuine
//    partial-vec test (distribute: vec S1 | scalar S2 recurrence | vec S3). The recurrence is a squaring map,
//    so the init keeps |b|<=1 (b=1) to stay bounded -- randomized-init differential testing must respect this.

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(iterations, 2); nl++) {
        for (int i = 1; i < LEN_1D; i++) {
            a[i] += b[i] * c[i];
            b[i] = b[i - 1] * b[i - 1] * a[i];
            a[i] -= b[i] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.3

real_t s231(struct args_t * func_args)
{
//    loop interchange
//    loop with data dependency

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; ++i) {
            for (int j = 1; j < LEN_2D; j++) {
                aa[j][i] = aa[j - 1][i] + bb[j][i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.3

real_t s232(struct args_t * func_args)
{

//    loop interchange
//    interchanging of triangular loops

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            for (int i = 1; i <= j; i++) {
                aa[j][i] = aa[j][i-1]*aa[j][i-1]+bb[j][i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s1232(struct args_t * func_args)
{

//    loop interchange
//    interchanging of triangular loops

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int j = 0; j < LEN_2D; j++) {
            for (int i = j; i < LEN_2D; i++) {
                aa[i][j] = bb[i][j] + cc[i][j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.3

real_t s233(struct args_t * func_args)
{

//    loop interchange
//    interchanging with one of two inner loops

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s2233(struct args_t * func_args)
{

//    loop interchange
//    interchanging with one of two inner loops

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.3
real_t s235(struct args_t * func_args)
{

//    loop interchanging
//    imperfectly nested loops

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 200*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            a[i] += b[i] * c[i];
            for (int j = 1; j < LEN_2D; j++) {
                aa[j][i] = aa[j-1][i] + bb[j][i] * a[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.4

real_t s241(struct args_t * func_args)
{

//    node splitting
//    preloading necessary to allow vectorization

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            a[i] = b[i] * c[i  ] * d[i];
            b[i] = a[i] * a[i+1] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.4

//int s242(real_t s1, real_t s2)
real_t s242(struct args_t * func_args)
{

//    node splitting

    struct{real_t a;real_t b;} * x = func_args->arg_info;
    real_t s1 = x->a;
    real_t s2 = x->b;

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);

    print_MaxDV = false; // disable MaxDV printing for non-tuned loops
    if (is_selected("s242_tuned", NODE_SPLITTING|TUNED, &params)) { // this condition check may have performance overhead.
        MaxDV_save_arrays(ARRAY_A);
    }

    return calc_checksum(__func__);
}

// %2.4

real_t s243(struct args_t * func_args)
{

//    node splitting
//    false dependence cycle breaking

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            a[i] = b[i] + c[i  ] * d[i];
            b[i] = a[i] + d[i  ] * e[i];
            a[i] = b[i] + a[i+1] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.4

real_t s244(struct args_t * func_args)
{

//    node splitting
//    false dependence cycle breaking

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; ++i) {
            a[i] = b[i] + c[i] * d[i];
            b[i] = c[i] + b[i];
            a[i+1] = b[i] + a[i+1] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s1244(struct args_t * func_args)
{

//    node splitting
//    cycle with ture and anti dependency

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            a[i] = b[i] + c[i] * c[i] + b[i]*b[i] + c[i];
            d[i] = a[i] + a[i+1];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s2244(struct args_t * func_args)
{

//    node splitting
//    cycle with ture and anti dependency

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++) {
            a[i+1] = b[i] + e[i];
            a[i] = b[i] + c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.5

real_t s251(struct args_t * func_args)
{

//    scalar and array expansion
//    scalar expansion

    initialise_arrays(__func__);
    BENCH_START(func_args);

    real_t s;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            s = b[i] + c[i] * d[i];
            a[i] = s * s;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s1251(struct args_t * func_args)
{

//    scalar and array expansion
//    scalar expansion

    initialise_arrays(__func__);
    BENCH_START(func_args);

    real_t s;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            s = b[i]+c[i];
            b[i] = a[i]+d[i];
            a[i] = s*e[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s2251(struct args_t * func_args)
{

//    scalar and array expansion
//    scalar expansion

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        real_t s = (real_t)0.0;
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = s*e[i];
            s = b[i]+c[i];
            b[i] = a[i]+d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s3251(struct args_t * func_args)
{

//    scalar and array expansion
//    scalar expansion

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D-1; i++){
            a[i+1] = b[i]+c[i];
            b[i]   = c[i]*e[i];
            d[i]   = a[i]*e[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.5

real_t s252(struct args_t * func_args)
{

//    scalar and array expansion
//    loop with ambiguous scalar temporary

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.5

real_t s253(struct args_t * func_args)
{

//    scalar and array expansion
//    scalar expansio assigned under if

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.5

real_t s254(struct args_t * func_args)
{

//    scalar and array expansion
//    carry around variable

    initialise_arrays(__func__);
    BENCH_START(func_args);

    real_t x;
    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        x = b[LEN_1D-1];
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = (b[i] + x) * (real_t).5;
            x = b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.5

real_t s255(struct args_t * func_args)
{

//    scalar and array expansion
//    carry around variables, 2 levels

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.5

real_t s256(struct args_t * func_args)
{

//    scalar and array expansion
//    array expansion

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 1; j < LEN_2D; j++) {
                a[j] = (real_t)1.0 - a[j - 1];
                aa[j][i] = a[j] + bb[j][i]*d[j];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.5

real_t s257(struct args_t * func_args)
{

//    scalar and array expansion
//    array expansion

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(10, LEN_2D); nl++) {
        for (int i = 1; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                a[i] = aa[j][i] - a[i-1];
                aa[j][i] = a[i] + bb[j][i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s258(struct args_t * func_args)
{

//    scalar and array expansion
//    wrap-around scalar under an if

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.7

real_t s261(struct args_t * func_args)
{

//    scalar and array expansion
//    wrap-around scalar under an if

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s271(struct args_t * func_args)
{

//    control flow
//    loop with singularity handling

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 4*iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (b[i] > (real_t)0.) {
                a[i] += b[i] * c[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.7

//int s272(real_t t)
real_t s272(struct args_t * func_args)
{

//    control flow
//    loop with independent conditional

    int t = *(int*)func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (e[i] >= t) {
                a[i] += c[i] * d[i];
                b[i] += c[i] * c[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.7

real_t s273(struct args_t * func_args)
{

//    control flow
//    simple loop with dependent conditional

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += d[i] * e[i];
            if (a[i] < (real_t)0.)
                b[i] += d[i] * e[i];
            c[i] += a[i] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.7

real_t s274(struct args_t * func_args)
{

//    control flow
//    complex loop with dependent conditional

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.7

real_t s275(struct args_t * func_args)
{

//    control flow
//    if around inner loop, interchanging needed

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s2275(struct args_t * func_args)
{

//    loop distribution is needed to be able to interchange

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 100*BENCH_ITERS(1, LEN_2D); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                aa[j][i] = aa[j][i] + bb[j][i] * cc[j][i];
            }
            a[i] = b[i] + c[i] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.7

real_t s276(struct args_t * func_args)
{

//    control flow
//    if test using loop index

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.7
real_t s277(struct args_t * func_args)
{

//    control flow
//    test for dependences arising from guard variable computation.

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.7

real_t s278(struct args_t * func_args)
{

//    control flow
//    if/goto to block if-then-else

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.7

real_t s279(struct args_t * func_args)
{

//    control flow
//    vector if/gotos

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s1279(struct args_t * func_args)
{

//    control flow
//    vector if/gotos

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.7

//int s2710( real_t x)
real_t s2710(struct args_t * func_args)
{

//    control flow
//    scalar and vector ifs

    int x = *(int*)func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.7

real_t s2711(struct args_t * func_args)
{

//    control flow
//    semantic if removal

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 4*iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (b[i] != (real_t)0.0) {
                a[i] += b[i] * c[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.7

real_t s2712(struct args_t * func_args)
{

//    control flow
//    if to elemental min

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 4*iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (a[i] > b[i]) {
                a[i] += b[i] * c[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.8

real_t s281(struct args_t * func_args)
{

//    crossing thresholds
//    index set splitting
//    reverse data access

    initialise_arrays(__func__);
    BENCH_START(func_args);

    real_t x;
    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            x = a[LEN_1D-i-1] + b[i] * c[i];
            a[i] = x-(real_t)1.0;
            b[i] = x;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s1281(struct args_t * func_args)
{

//    crossing thresholds
//    index set splitting
//    reverse data access

    initialise_arrays(__func__);
    BENCH_START(func_args);

    real_t x;
    for (int nl = 0; nl < 4*iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            x = b[i]*c[i] + a[i]*d[i] + e[i];
            a[i] = x-(real_t)1.0;
            b[i] = x;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.9

real_t s291(struct args_t * func_args)
{

//    loop peeling
//    wrap around variable, 1 level

    initialise_arrays(__func__);
    BENCH_START(func_args);

    int im1;
    for (int nl = 0; nl < 2*iterations; nl++) {
        im1 = LEN_1D-1;
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = (b[i] + b[im1]) * (real_t).5;
            im1 = i;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.9

real_t s292(struct args_t * func_args)
{

//    loop peeling
//    wrap around variable, 2 levels
//    similar to S291

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.9

real_t s293(struct args_t * func_args)
{

//    loop peeling
//    a(i)=a(0) with actual dependence cycle, loop is vectorizable

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 4*iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = a[0];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.10

real_t s2101(struct args_t * func_args)
{

//    diagonals
//    main diagonal calculation
//    jump in data access

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 10*iterations; nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            aa[i][i] += bb[i][i] * cc[i][i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.12

real_t s2102(struct args_t * func_args)
{

//    diagonals
//    identity matrix, best results vectorize both inner and outer loops

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        for (int i = 0; i < LEN_2D; i++) {
            for (int j = 0; j < LEN_2D; j++) {
                aa[j][i] = (real_t)0.;
            }
            aa[i][i] = (real_t)1.;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %2.11

real_t s2111(struct args_t * func_args)
{

//    wavefronts, it will make jump in data access

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        for (int j = 1; j < LEN_2D; j++) {
            for (int i = 1; i < LEN_2D; i++) {
                aa[j][i] = (aa[j][i-1] + aa[j-1][i])/1.9f;
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// **********************************************************
//                                *
//            IDIOM RECOGNITION            *
//                                *
// **********************************************************

// %3.1

real_t s311(struct args_t * func_args)
{

//    reductions
//    sum reduction

    initialise_arrays(__func__);
    BENCH_START(func_args);

    real_t sum;
    for (int nl = 0; nl < iterations*10; nl++) {
        sum = (real_t)0.;
        for (int i = 0; i < LEN_1D; i++) {
            sum += a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, sum);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t test(real_t* A){
  real_t s = (real_t)0.0;
  for (int i = 0; i < 4; i++)
    s += A[i];
  return s;
}

real_t s31111(struct args_t * func_args)
{

//    reductions
//    sum reduction

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}
    
// %3.1

real_t s312(struct args_t * func_args)
{

//    reductions
//    product reduction

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %3.1
real_t s313(struct args_t * func_args)
{

//    reductions
//    dot product

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %3.1

real_t s314(struct args_t * func_args)
{

//    reductions
//    if to max reduction

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %3.1

real_t s315(struct args_t * func_args)
{

//    reductions
//    if to max with index reductio 1 dimension

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %3.1

real_t s316(struct args_t * func_args)
{

//    reductions
//    if to min reduction

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}
// %3.1

real_t s317(struct args_t * func_args)
{

//    reductions
//    product reductio vectorize with
//    1. scalar expansion of factor, and product reduction
//    2. closed form solution: q = factor**n

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %3.1

//int s318( int inc)
real_t s318(struct args_t * func_args)
{

//    reductions
//    isamax, max absolute value, increments not equal to 1

    int inc = *(int*)func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %3.1

real_t s319(struct args_t * func_args)
{

//    reductions
//    coupled reductions

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %3.1

real_t s3110(struct args_t * func_args)
{

//    reductions
//    if to max with index reductio 2 dimensions
//    similar to S315

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

real_t s13110(struct args_t * func_args)
{

//    reductions
//    max reduction, 2 dimensions
//    NOTE: corrected in this suite. Maleki's s13110 was a max-only reduction mislabeled with s3110's
//    "index reduction" comment; TSVC_2 "fixed" it toward the comment (added xindex/yindex), making it a
//    byte-identical DUPLICATE of s3110. We restore a correct, distinct 2D max-reduction: comment, loop, and
//    checksum all agree (no index). Standard TSVC_2's s13110 == s3110 (duplicate); ours is the intended max-only.

    initialise_arrays(__func__);
    BENCH_START(func_args);

    real_t max, chksum;
    for (int nl = 0; nl < 100*(BENCH_ITERS(1, LEN_2D)); nl++) {
        max = aa[(0)][0];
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
}

// %3.1

real_t s3111(struct args_t * func_args)
{

//    reductions
//    conditional sum reduction

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %3.1

real_t s3112(struct args_t * func_args)
{

//    reductions
//    sum reduction saving running sums

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %3.1

real_t s3113(struct args_t * func_args)
{

//    reductions
//    maximum of absolute value

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %3.2

real_t s321(struct args_t * func_args)
{

//    recurrences
//    first order linear recurrence

    initialise_arrays("s321");
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 1; i < LEN_1D; i++) {
            a[i] += a[i-1] * b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum("s321");
}

// %3.2

real_t s322(struct args_t * func_args)
{

//    recurrences
//    second order linear recurrence

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 2; i < LEN_1D; i++) {
            a[i] = a[i] + a[i - 1] * b[i] + a[i - 2] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %3.2

real_t s323(struct args_t * func_args)
{

//    recurrences
//    coupled recurrence

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 1; i < LEN_1D; i++) {
            a[i] = b[i-1] + c[i] * d[i]; 
            b[i] = a[i] + c[i] * e[i];
        }

        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %3.3

real_t s331(struct args_t * func_args)
{

//    search loops
//    if to last-1

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %3.3
//int s332( real_t t)
real_t s332(struct args_t * func_args)
{

//    search loops
//    first value greater than threshold

    int t = *(int*)func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %3.4

real_t s341(struct args_t * func_args)
{

//    packing
//    pack positive values
//    not vectorizable, value of j in unknown at each iteration

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %3.4

real_t s342(struct args_t * func_args)
{

//    packing
//    unpacking
//    not vectorizable, value of j in unknown at each iteration

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %3.4

real_t s343(struct args_t * func_args)
{

//    packing
//    pack 2-d array into one dimension
//    not vectorizable, value of k in unknown at each iteration

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %3.5

real_t s351(struct args_t * func_args)
{

//    loop rerolling
//    unrolled saxpy

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s1351(struct args_t * func_args)
{

//    induction pointer recognition

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %3.5

real_t s352(struct args_t * func_args)
{

//    loop rerolling
//    unrolled dot product

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %3.5

//int s353(int* __restrict__ ip)
real_t s353(struct args_t * func_args)
{

//    loop rerolling
//    unrolled sparse saxpy
//    gather is required

    int * __restrict__ ip = func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// **********************************************************
//                                *
//             LANGUAGE COMPLETENESS            *
//                                *
// **********************************************************

// %4.1
// %4.2

real_t s421(struct args_t * func_args)
{

//    storage classes and equivalencing
//    equivalence- no overlap

    initialise_arrays(__func__);
    BENCH_START(func_args);

    xx = flat_2d_array;

    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        yy = xx;
        for (int i = 0; i < LEN_1D - 1; i++) {
            xx[i] = yy[i+1] + a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

real_t s1421(struct args_t * func_args)
{

//    storage classes and equivalencing
//    equivalence- no overlap

    initialise_arrays(__func__);
    BENCH_START(func_args);

    xx = &b[LEN_1D/2];

    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        for (int i = 0; i < LEN_1D/2; i++) {
            b[i] = xx[i] + a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.2

real_t s422(struct args_t * func_args)
{

//    storage classes and equivalencing
//    common and equivalence statement
//    anti-dependence, threshold of 4

    initialise_arrays(__func__);
    BENCH_START(func_args);

    xx = flat_2d_array + 4;

    for (int nl = 0; nl < BENCH_ITERS(8, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            xx[i] = flat_2d_array[i + 8] + a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.2

real_t s423(struct args_t * func_args)
{

//    storage classes and equivalencing
//    common and equivalenced variables - with anti-dependence

    // do this again here
    int vl = 64;
    xx = flat_2d_array + vl;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D - 1; i++) {
            flat_2d_array[i+1] = xx[i] + a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.2

real_t s424(struct args_t * func_args)
{

//    storage classes and equivalencing
//    common and equivalenced variables - overlap
//    vectorizeable in strips of 64 or less

    // do this again here
    int vl = 63;
    xx = flat_2d_array + vl;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 4); nl++) {
        for (int i = 0; i < LEN_1D - 1; i++) {
            xx[i+1] = flat_2d_array[i] + a[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 1.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.3

real_t s431(struct args_t * func_args)
{

//    parameters
//    parameter statement

    int k1=1;
    int k2=2;
    int k=2*k1-k2;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = a[i+k] + b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.4

real_t s441(struct args_t * func_args)
{

//    non-logical if's
//    arithmetic if

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.4

real_t s442(struct args_t * func_args)
{

//    non-logical if's
//    computed goto

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.4

real_t s443(struct args_t * func_args)
{

//    non-logical if's
//    arithmetic if

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.5

real_t s451(struct args_t * func_args)
{

//    intrinsic functions
//    intrinsics

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 5); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = sinf(b[i]) + cosf(c[i]);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.5

real_t s452(struct args_t * func_args)
{

//    intrinsic functions
//    seq function

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = b[i] + c[i] * (real_t) (i+1);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.5

real_t s453(struct args_t * func_args)
{

//    induction varibale recognition

    real_t s;

    initialise_arrays("s453");
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        s = 0.;
        for (int i = 0; i < LEN_1D; i++) {
            s += (real_t)2.;
            a[i] = s * b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum("s453");
}

// %4.7

int s471s(void)
{
// --  dummy subroutine call made in s471
    return 0;
}

real_t s471(struct args_t * func_args){

//    call statements

    int m = LEN_1D;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 2); nl++) {
        for (int i = 0; i < m; i++) {
            x[i] = b[i] + d[i] * d[i];
            s471s();
            b[i] = c[i] + d[i] * e[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.8

real_t s481(struct args_t * func_args)
{

//    non-local goto's
//    stop statement

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (d[i] < (real_t)0.) {
                exit (0);
            }
            a[i] += b[i] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.8

// %4.8
real_t s482(struct args_t * func_args)
{

//    non-local goto's
//    other loop exit with code before exit

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += b[i] * c[i];
            if (c[i] > b[i]) break;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.9

//int s491(int* __restrict__ ip)
real_t s491(struct args_t * func_args)
{

//    vector semantics
//    indirect addressing on lhs, store in sequence
//    scatter is required

    int * __restrict__ ip = func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[ip[i]] = b[i] + c[i] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.11

//int s4112(int* __restrict__ ip, real_t s)
real_t s4112(struct args_t * func_args)
{

//    indirect addressing
//    sparse saxpy
//    gather is required

    struct{int * __restrict__ a;real_t b;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    real_t s = x->b;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += b[ip[i]] * s;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.11

//int s4113(int* __restrict__ ip)
real_t s4113(struct args_t * func_args)
{

//    indirect addressing
//    indirect addressing on rhs and lhs
//    gather and scatter is required

    int * __restrict__ ip = func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[ip[i]] = b[ip[i]] + c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.11

//int s4114(int* ip, int n1)
real_t s4114(struct args_t * func_args)
{

//    indirect addressing
//    mix indirect addressing with variable lower and upper bounds
//    gather is required

    struct{int * __restrict__ a;int b;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    int n1 = x->b;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    int k;
    for (int nl = 0; nl < iterations; nl++) {
        for (int i = n1-1; i < LEN_1D; i++) {
            k = ip[i];
            a[i] = b[i] + c[LEN_1D-k+1-2] * d[i];
            k += 5;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.11

//int s4115(int* __restrict__ ip)
real_t s4115(struct args_t * func_args)
{

//    indirect addressing
//    sparse dot product
//    gather is required

    int * __restrict__ ip = func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %4.11

//int s4116(int* __restrict__ ip, int j, int inc)
real_t s4116(struct args_t * func_args)
{

//    indirect addressing
//    more complicated sparse sdot
//    gather is required

    struct{int * __restrict__ a;int b;int c;} * x = func_args->arg_info;
    int * __restrict__ ip = x->a;
    int j = x->b;
    int inc = x->c;

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %4.11

real_t s4117(struct args_t * func_args)
{

//    indirect addressing
//    seq function

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = b[i] + c[i/2] * d[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %4.12

real_t f(real_t a, real_t b){
    return a*b;
}

real_t s4121(struct args_t * func_args)
{

//    statement functions
//    elementwise multiplication

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < iterations; nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += f(b[i],c[i]);
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %5.1

real_t va(struct args_t * func_args)
{

//    control loops
//    vector assignment

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %5.1

//int vag( int* __restrict__ ip)
real_t vag(struct args_t * func_args)
{

//    control loops
//    vector assignment, gather
//    gather is required

    int * __restrict__ ip = func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = b[ip[i]];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %5.1

//int vas( int* __restrict__ ip)
real_t vas(struct args_t * func_args)
{

//    control loops
//    vector assignment, scatter
//    scatter is required

    int * __restrict__ ip = func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(2, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[ip[i]] = b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %5.1

real_t vif(struct args_t * func_args)
{

//    control loops
//    vector if

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            if (b[i] > (real_t)0.) {
                a[i] = b[i];
            }
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %5.1

real_t vpv(struct args_t * func_args)
{

//    control loops
//    vector plus vector

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %5.1

real_t vtv(struct args_t * func_args)
{

//    control loops
//    vector times vector

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(10, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] *= b[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %5.1

real_t vpvtv(struct args_t * func_args)
{

//    control loops
//    vector plus vector times vector

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += b[i] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %5.1

//real_t vpvts( real_t s)
real_t vpvts(struct args_t * func_args)
{

//    control loops
//    vector plus vector times scalar

    real_t s = *(int*)func_args->arg_info;

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(1, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += b[i] * s;
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %5.1

real_t vpvpv(struct args_t * func_args)
{

//    control loops
//    vector plus vector plus vector

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] += b[i] + c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %5.1

real_t vtvtv(struct args_t * func_args)
{

//    control loops
//    vector times vector times vector

    initialise_arrays(__func__);
    BENCH_START(func_args);

    for (int nl = 0; nl < BENCH_ITERS(4, 1); nl++) {
        for (int i = 0; i < LEN_1D; i++) {
            a[i] = a[i] * b[i] * c[i];
        }
        dummy(a, b, c, d, e, aa, bb, cc, 0.);
    }

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

// %5.1

real_t vsumr(struct args_t * func_args)
{

//    control loops
//    vector sum reduction

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %5.1

real_t vdotr(struct args_t * func_args)
{

//    control loops
//    vector dot product reduction

    initialise_arrays(__func__);
    BENCH_START(func_args);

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
}

// %5.1

real_t vbor(struct args_t * func_args)
{

//    control loops
//    basic operations rates, isolate arithmetic from memory traffic
//    all combinations of three, 59 flops for 6 loads and 1 store.

    initialise_arrays(__func__);
    BENCH_START(func_args);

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

    BENCH_STOP(func_args);
    return calc_checksum(__func__);
}

typedef real_t(*test_function_t)(struct args_t *);

void time_function(test_function_t vector_func, void * arg_info)
{
    struct args_t func_args = {.arg_info=arg_info};

    double result = vector_func(&func_args);

#ifdef SIMULATOR
    uint64_t count = func_args.c2 - func_args.c1;
    //printf("%12lu\t%f\n", count, result);
    printf("%22lu | %16.9g | %16a | ", count, result, result);
#else
    double tic=func_args.t1.tv_sec+(func_args.t1.tv_usec/1000000.0);
    double toc=func_args.t2.tv_sec+(func_args.t2.tv_usec/1000000.0);

    double taken = toc-tic;

    printf("%22.3f | %16.9g | %16a | ", taken, result, result);
#endif

    if (print_MaxDV) {
        if (MaxDV > 0. || MaxDV_ratio > 0.)
            printf("%16.9g | %13s[%5d] | %16.9g | %13s[%5d]\n", MaxDV, array_names[MaxDV_arr_index], MaxDV_index, MaxDV_ratio, array_names[MaxDV_ratio_arr_index], MaxDV_ratio_index);
        else
            printf("%16.9g | %20s | %16.9g | %20s\n", MaxDV, "--", MaxDV_ratio, "--");
    }
    else {
        printf("%16s | %20s | %16s | %20s\n", "--", "--", "--", "--");
    }
    print_MaxDV = false;
}

int main(int argc, char ** argv){
    //run_params_t params = parse_args(argc, argv);
    parse_args(argc, argv); // wcwang: params is now a global variable declared in common.c

    int n1 = 1;
    int n3 = 1;
    int* ip;
    real_t s1,s2;
    init(&ip, &s1, &s2);


    struct loop_t {
        test_function_t func;
        void *arg;
        const char *name;
        unsigned int tags;
    };

    #define LOOP(fn, arg, tags)  { fn, arg, #fn, tags }

    struct loop_t all_loops[] = {
        LOOP(s000, NULL, LINEAR_DEPENDENCE),
        LOOP(s000_tuned, NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s111,  NULL, LINEAR_DEPENDENCE),
        LOOP(s111_tuned,  NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s1111, NULL, LINEAR_DEPENDENCE),
        LOOP(s1111_tuned, NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s112, NULL, LINEAR_DEPENDENCE),
        LOOP(s112_tuned, NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s1112, NULL, LINEAR_DEPENDENCE),
        LOOP(s1112_tuned, NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s113, NULL, LINEAR_DEPENDENCE),
        LOOP(s113_tuned, NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s1113, NULL, LINEAR_DEPENDENCE),
        LOOP(s1113_tuned, NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s114, NULL, LINEAR_DEPENDENCE),
        LOOP(s114_tuned, NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s115, NULL, LINEAR_DEPENDENCE),
        LOOP(s115_tuned, NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s1115, NULL, LINEAR_DEPENDENCE),
        LOOP(s1115_tuned, NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s116, NULL, LINEAR_DEPENDENCE),
        LOOP(s116_tuned, NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s118, NULL, LINEAR_DEPENDENCE),
        LOOP(s118_tuned, NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s119, NULL, LINEAR_DEPENDENCE),
        LOOP(s119_tuned, NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s1119, NULL, LINEAR_DEPENDENCE),
        LOOP(s1119_tuned, NULL, LINEAR_DEPENDENCE|TUNED),
        LOOP(s121, NULL, INDUCTION_VARIABLE),
        LOOP(s121_tuned, NULL, INDUCTION_VARIABLE|TUNED),
        LOOP(s122, (&(struct{int a;int b;}){n1, n3}), INDUCTION_VARIABLE),
        LOOP(s122_tuned, (&(struct{int a;int b;}){n1, n3}), INDUCTION_VARIABLE|TUNED),
        LOOP(s123, NULL, INDUCTION_VARIABLE),
        LOOP(s123_tuned, NULL, INDUCTION_VARIABLE|TUNED),
        LOOP(s124, NULL, INDUCTION_VARIABLE),
        LOOP(s124_tuned, NULL, INDUCTION_VARIABLE|TUNED),
        LOOP(s125, NULL, INDUCTION_VARIABLE),
        LOOP(s125_tuned, NULL, INDUCTION_VARIABLE|TUNED),
        LOOP(s126, NULL, INDUCTION_VARIABLE),
        LOOP(s126_tuned, NULL, INDUCTION_VARIABLE|TUNED),
        LOOP(s127, NULL, INDUCTION_VARIABLE),
        LOOP(s127_tuned, NULL, INDUCTION_VARIABLE|TUNED),
        LOOP(s128, NULL, INDUCTION_VARIABLE),
        LOOP(s128_tuned, NULL, INDUCTION_VARIABLE|TUNED),
        LOOP(s131, NULL, GLOBAL_DATA_FLOW),
        LOOP(s131_tuned, NULL, GLOBAL_DATA_FLOW|TUNED),
        LOOP(s132, NULL, GLOBAL_DATA_FLOW),
        LOOP(s132_tuned, NULL, GLOBAL_DATA_FLOW|TUNED),
        LOOP(s141, NULL, GLOBAL_DATA_FLOW),
        LOOP(s141_tuned, NULL, GLOBAL_DATA_FLOW|TUNED),
        LOOP(s151, NULL, GLOBAL_DATA_FLOW),
        LOOP(s151_tuned, NULL, GLOBAL_DATA_FLOW|TUNED),
        LOOP(s152, NULL, GLOBAL_DATA_FLOW),
        LOOP(s152_tuned, NULL, GLOBAL_DATA_FLOW|TUNED),
        LOOP(s161, NULL, CONTROL_FLOW),
        LOOP(s161_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s1161, NULL, CONTROL_FLOW),
        LOOP(s1161_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s162, &n1, CONTROL_FLOW),
        LOOP(s162_tuned, &n1, CONTROL_FLOW|TUNED),
        LOOP(s171, &n1, SYMBOLICS),
        LOOP(s171_tuned, &n1, SYMBOLICS|TUNED),
        LOOP(s172, (&(struct{int a;int b;}){n1, n3}), SYMBOLICS),
        LOOP(s172_tuned, (&(struct{int a;int b;}){n1, n3}), SYMBOLICS|TUNED),
        LOOP(s173, NULL, SYMBOLICS),
        LOOP(s173_tuned, NULL, SYMBOLICS|TUNED),
        LOOP(s174, (&(struct{int a;}){LEN_1D/2}), SYMBOLICS),
        LOOP(s174_tuned, (&(struct{int a;}){LEN_1D/2}), SYMBOLICS|TUNED),
        LOOP(s175, &n1, SYMBOLICS),
        LOOP(s175_tuned, &n1, SYMBOLICS|TUNED),
        LOOP(s176, NULL, SYMBOLICS),
        LOOP(s176_tuned, NULL, SYMBOLICS|TUNED),
        LOOP(s211, NULL, STATEMENT_REORDERING),
        LOOP(s211_tuned, NULL, STATEMENT_REORDERING|TUNED),
        LOOP(s212, NULL, STATEMENT_REORDERING),
        LOOP(s212_tuned, NULL, STATEMENT_REORDERING|TUNED),
        LOOP(s1213, NULL, STATEMENT_REORDERING),
        LOOP(s1213_tuned, NULL, STATEMENT_REORDERING|TUNED),
        LOOP(s221, NULL, LOOP_RESTRUCTURING),
        LOOP(s221_tuned, NULL, LOOP_RESTRUCTURING|TUNED),
        LOOP(s1221, NULL, LOOP_RESTRUCTURING),
        LOOP(s1221_tuned, NULL, LOOP_RESTRUCTURING|TUNED),
        LOOP(s222, NULL, LOOP_RESTRUCTURING),
        LOOP(s222_tuned, NULL, LOOP_RESTRUCTURING|TUNED),
        LOOP(s231, NULL, LOOP_RESTRUCTURING),
        LOOP(s231_tuned, NULL, LOOP_RESTRUCTURING|TUNED),
        LOOP(s232, NULL, LOOP_RESTRUCTURING),
        LOOP(s232_tuned, NULL, LOOP_RESTRUCTURING|TUNED),
        LOOP(s1232, NULL, LOOP_RESTRUCTURING),
        LOOP(s1232_tuned, NULL, LOOP_RESTRUCTURING|TUNED),
        LOOP(s233, NULL, LOOP_RESTRUCTURING),
        LOOP(s233_tuned, NULL, LOOP_RESTRUCTURING|TUNED),
        LOOP(s2233, NULL, LOOP_RESTRUCTURING),
        LOOP(s2233_tuned, NULL, LOOP_RESTRUCTURING|TUNED),
        LOOP(s235, NULL, LOOP_RESTRUCTURING),
        LOOP(s235_tuned, NULL, LOOP_RESTRUCTURING|TUNED),
        LOOP(s241, NULL, NODE_SPLITTING),
        LOOP(s241_tuned, NULL, NODE_SPLITTING|TUNED),
        LOOP(s242, (&(struct{real_t a;real_t b;}){s1, s2}), NODE_SPLITTING),
        LOOP(s242_tuned, (&(struct{real_t a;real_t b;}){s1, s2}), NODE_SPLITTING|TUNED),
        LOOP(s243, NULL, NODE_SPLITTING),
        LOOP(s243_tuned, NULL, NODE_SPLITTING|TUNED),
        LOOP(s244, NULL, NODE_SPLITTING),
        LOOP(s244_tuned, NULL, NODE_SPLITTING|TUNED),
        LOOP(s1244, NULL, NODE_SPLITTING),
        LOOP(s1244_tuned, NULL, NODE_SPLITTING|TUNED),
        LOOP(s2244, NULL, NODE_SPLITTING),
        LOOP(s2244_tuned, NULL, NODE_SPLITTING|TUNED),
        LOOP(s251, NULL, EXPANSION),
        LOOP(s251_tuned, NULL, EXPANSION|TUNED),
        LOOP(s1251, NULL, EXPANSION),
        LOOP(s1251_tuned, NULL, EXPANSION|TUNED),
        LOOP(s2251, NULL, EXPANSION),
        LOOP(s2251_tuned, NULL, EXPANSION|TUNED),
        LOOP(s3251, NULL, EXPANSION),
        LOOP(s3251_tuned, NULL, EXPANSION|TUNED),
        LOOP(s252, NULL, EXPANSION),
        LOOP(s252_tuned, NULL, EXPANSION|TUNED),
        LOOP(s253, NULL, EXPANSION),
        LOOP(s253_tuned, NULL, EXPANSION|TUNED),
        LOOP(s254, NULL, EXPANSION),
        LOOP(s254_tuned, NULL, EXPANSION|TUNED),
        LOOP(s255, NULL, EXPANSION),
        LOOP(s255_tuned, NULL, EXPANSION|TUNED),
        LOOP(s256, NULL, EXPANSION),
        LOOP(s256_tuned, NULL, EXPANSION|TUNED),
        LOOP(s257, NULL, EXPANSION),
        LOOP(s257_tuned, NULL, EXPANSION|TUNED),
        LOOP(s258, NULL, EXPANSION),
        LOOP(s258_tuned, NULL, EXPANSION|TUNED),
        LOOP(s261, NULL, EXPANSION),
        LOOP(s261_tuned, NULL, EXPANSION|TUNED),
        LOOP(s271, NULL, CONTROL_FLOW),
        LOOP(s271_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s272, &s1, CONTROL_FLOW),
        LOOP(s272_tuned, &s1, CONTROL_FLOW|TUNED),
        LOOP(s273, NULL, CONTROL_FLOW),
        LOOP(s273_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s274, NULL, CONTROL_FLOW),
        LOOP(s274_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s275, NULL, CONTROL_FLOW),
        LOOP(s275_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s2275, NULL, CONTROL_FLOW),
        LOOP(s2275_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s276, NULL, CONTROL_FLOW),
        LOOP(s276_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s277, NULL, CONTROL_FLOW),
        LOOP(s277_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s278, NULL, CONTROL_FLOW),
        LOOP(s278_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s279, NULL, CONTROL_FLOW),
        LOOP(s279_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s1279, NULL, CONTROL_FLOW),
        LOOP(s1279_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s2710, &s1, CONTROL_FLOW),
        LOOP(s2710_tuned, &s1, CONTROL_FLOW|TUNED),
        LOOP(s2711, NULL, CONTROL_FLOW),
        LOOP(s2711_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s2712, NULL, CONTROL_FLOW),
        LOOP(s2712_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s281, NULL, CROSSING_THRESHOLDS),
        LOOP(s281_tuned, NULL, CROSSING_THRESHOLDS|TUNED),
        LOOP(s1281, NULL, CROSSING_THRESHOLDS),
        LOOP(s1281_tuned, NULL, CROSSING_THRESHOLDS|TUNED),
        LOOP(s291, NULL, CROSSING_THRESHOLDS),
        LOOP(s291_tuned, NULL, CROSSING_THRESHOLDS|TUNED),
        LOOP(s292, NULL, CROSSING_THRESHOLDS),
        LOOP(s292_tuned, NULL, CROSSING_THRESHOLDS|TUNED),
        LOOP(s293, NULL, CROSSING_THRESHOLDS),
        LOOP(s293_tuned, NULL, CROSSING_THRESHOLDS|TUNED),
        LOOP(s2101, NULL, CROSSING_THRESHOLDS),
        LOOP(s2101_tuned, NULL, CROSSING_THRESHOLDS|TUNED),
        LOOP(s2102, NULL, CROSSING_THRESHOLDS),
        LOOP(s2102_tuned, NULL, CROSSING_THRESHOLDS|TUNED),
        LOOP(s2111, NULL, CROSSING_THRESHOLDS),
        LOOP(s2111_tuned, NULL, CROSSING_THRESHOLDS|TUNED),
        LOOP(s311, NULL, REDUCTIONS),
        LOOP(s311_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s31111, NULL, REDUCTIONS),
        LOOP(s31111_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s312, NULL, REDUCTIONS),
        LOOP(s312_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s313, NULL, REDUCTIONS),
        LOOP(s313_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s314, NULL, REDUCTIONS),
        LOOP(s314_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s315, NULL, REDUCTIONS),
        LOOP(s315_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s316, NULL, REDUCTIONS),
        LOOP(s316_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s317, NULL, REDUCTIONS),
        LOOP(s317_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s318, &n1, REDUCTIONS),
        LOOP(s318_tuned, &n1, REDUCTIONS|TUNED),
        LOOP(s319, NULL, REDUCTIONS),
        LOOP(s319_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s3110, NULL, REDUCTIONS),
        LOOP(s3110_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s13110, NULL, REDUCTIONS),
        LOOP(s13110_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s3111, NULL, REDUCTIONS),
        LOOP(s3111_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s3112, NULL, REDUCTIONS),
        LOOP(s3112_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s3113, NULL, REDUCTIONS),
        LOOP(s3113_tuned, NULL, REDUCTIONS|TUNED),
        LOOP(s321, NULL, RECURRENCES),
        LOOP(s321_tuned, NULL, RECURRENCES|TUNED),
        LOOP(s322, NULL, RECURRENCES),
        LOOP(s322_tuned, NULL, RECURRENCES|TUNED),
        LOOP(s323, NULL, RECURRENCES),
        LOOP(s323_tuned, NULL, RECURRENCES|TUNED),
        LOOP(s331, NULL, SEARCHING),
        LOOP(s331_tuned, NULL, SEARCHING|TUNED),
        LOOP(s332, &s1, SEARCHING),
        LOOP(s332_tuned, &s1, SEARCHING|TUNED),
        LOOP(s341, NULL, PACKING),
        LOOP(s341_tuned, NULL, PACKING|TUNED),
        LOOP(s342, NULL, PACKING),
        LOOP(s342_tuned, NULL, PACKING|TUNED),
        LOOP(s343, NULL, PACKING),
        LOOP(s343_tuned, NULL, PACKING|TUNED),
        LOOP(s351, NULL, LOOP_REROLLING),
        LOOP(s351_tuned, NULL, LOOP_REROLLING|TUNED),
        LOOP(s1351, NULL, LOOP_REROLLING),
        LOOP(s1351_tuned, NULL, LOOP_REROLLING|TUNED),
        LOOP(s352, NULL, LOOP_REROLLING),
        LOOP(s352_tuned, NULL, LOOP_REROLLING|TUNED),
        LOOP(s353, ip, LOOP_REROLLING),
        LOOP(s353_tuned, ip, LOOP_REROLLING|TUNED),
        LOOP(s421, NULL, EQUIVALENCING),
        LOOP(s421_tuned, NULL, EQUIVALENCING|TUNED),
        LOOP(s1421, NULL, EQUIVALENCING),
        LOOP(s1421_tuned, NULL, EQUIVALENCING|TUNED),
        LOOP(s422, NULL, EQUIVALENCING),
        LOOP(s422_tuned, NULL, EQUIVALENCING|TUNED),
        LOOP(s423, NULL, EQUIVALENCING),
        LOOP(s423_tuned, NULL, EQUIVALENCING|TUNED),
        LOOP(s424, NULL, EQUIVALENCING),
        LOOP(s424_tuned, NULL, EQUIVALENCING|TUNED),
        LOOP(s431, NULL, GLOBAL_DATA_FLOW),
        LOOP(s431_tuned, NULL, GLOBAL_DATA_FLOW|TUNED),
        LOOP(s441, NULL, CONTROL_FLOW),
        LOOP(s441_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s442, NULL, CONTROL_FLOW),
        LOOP(s442_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s443, NULL, CONTROL_FLOW),
        LOOP(s443_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s451, NULL, 0),
        LOOP(s451_tuned, NULL, TUNED),
        LOOP(s452, NULL, GLOBAL_DATA_FLOW),
        LOOP(s452_tuned, NULL, GLOBAL_DATA_FLOW|TUNED),
        LOOP(s453, NULL, INDUCTION_VARIABLE),
        LOOP(s453_tuned, NULL, INDUCTION_VARIABLE|TUNED),
        LOOP(s471, NULL, GLOBAL_DATA_FLOW),
        LOOP(s471_tuned, NULL, GLOBAL_DATA_FLOW|TUNED),
        LOOP(s481, NULL, CONTROL_FLOW),
        LOOP(s481_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s482, NULL, CONTROL_FLOW),
        LOOP(s482_tuned, NULL, CONTROL_FLOW|TUNED),
        LOOP(s491, ip, INDIRECT_ADDRESSING),
        LOOP(s491_tuned, ip, INDIRECT_ADDRESSING|TUNED),
        LOOP(s4112, (&(struct{int*a;real_t b;}){ip, s1}), INDIRECT_ADDRESSING),
        LOOP(s4112_tuned, (&(struct{int*a;real_t b;}){ip, s1}), INDIRECT_ADDRESSING|TUNED),
        LOOP(s4113, ip, INDIRECT_ADDRESSING),
        LOOP(s4113_tuned, ip, INDIRECT_ADDRESSING|TUNED),
        LOOP(s4114, (&(struct{int*a;int b;}){ip, n1}), INDIRECT_ADDRESSING),
        LOOP(s4114_tuned, (&(struct{int*a;int b;}){ip, n1}), INDIRECT_ADDRESSING|TUNED),
        LOOP(s4115, ip, INDIRECT_ADDRESSING),
        LOOP(s4115_tuned, ip, INDIRECT_ADDRESSING|TUNED),
        LOOP(s4116, (&(struct{int * a; int b; int c;}){ip, LEN_2D/2, n1}), INDIRECT_ADDRESSING),
        LOOP(s4116_tuned, (&(struct{int * a; int b; int c;}){ip, LEN_2D/2, n1}), INDIRECT_ADDRESSING|TUNED),
        LOOP(s4117, NULL, INDIRECT_ADDRESSING),
        LOOP(s4117_tuned, NULL, INDIRECT_ADDRESSING|TUNED),
        LOOP(s4121, NULL, GLOBAL_DATA_FLOW),
        LOOP(s4121_tuned, NULL, GLOBAL_DATA_FLOW|TUNED),
        LOOP(va, NULL, CONTROL_LOOPS),
        LOOP(va_tuned, NULL, CONTROL_LOOPS|TUNED),
        LOOP(vag, ip, CONTROL_LOOPS),
        LOOP(vag_tuned, ip, CONTROL_LOOPS|TUNED),
        LOOP(vas, ip, CONTROL_LOOPS),
        LOOP(vas_tuned, ip, CONTROL_LOOPS|TUNED),
        LOOP(vif, NULL, CONTROL_LOOPS),
        LOOP(vif_tuned, NULL, CONTROL_LOOPS|TUNED),
        LOOP(vpv, NULL, CONTROL_LOOPS),
        LOOP(vpv_tuned, NULL, CONTROL_LOOPS|TUNED),
        LOOP(vtv, NULL, CONTROL_LOOPS),
        LOOP(vtv_tuned, NULL, CONTROL_LOOPS|TUNED),
        LOOP(vpvtv, NULL, CONTROL_LOOPS),
        LOOP(vpvtv_tuned, NULL, CONTROL_LOOPS|TUNED),
        LOOP(vpvts, &s1, CONTROL_LOOPS),
        LOOP(vpvts_tuned, &s1, CONTROL_LOOPS|TUNED),
        LOOP(vpvpv, NULL, CONTROL_LOOPS),
        LOOP(vpvpv_tuned, NULL, CONTROL_LOOPS|TUNED),
        LOOP(vtvtv, NULL, CONTROL_LOOPS),
        LOOP(vtvtv_tuned, NULL, CONTROL_LOOPS|TUNED),
        LOOP(vsumr, NULL, CONTROL_LOOPS),
        LOOP(vsumr_tuned, NULL, CONTROL_LOOPS|TUNED),
        LOOP(vdotr, NULL, CONTROL_LOOPS),
        LOOP(vdotr_tuned, NULL, CONTROL_LOOPS|TUNED),
        LOOP(vbor, NULL, CONTROL_LOOPS),
        LOOP(vbor_tuned, NULL, CONTROL_LOOPS|TUNED),
    };

    #undef LOOP

    int num_loops = (int)(sizeof(all_loops) / sizeof(all_loops[0]));

    printf("num_loops = %d (%d/%d tuned)\n", num_loops, num_loops - 151, 151);

#ifdef SIMULATOR
    //printf("%-14sInstCount \tChecksum\n", "Loop");
    printf("%-14s | %-22s | %-16s | %-16s | %-16s | %-20s | %-16s | %-20s\n", "Loop", "InstCount", "Checksum", "Checksum(Hex)", "Max Diff-Value", "ValueIDX", "Max Diff-Ratio", "RatioIDX");
#else
    //printf("%-14sTime(sec) \tChecksum\n", "Loop");
    printf("%-14s | %-22s | %-16s | %-16s | %-16s | %-20s | %-16s | %-20s\n", "Loop", "Time(sec)", "Checksum", "Checksum(Hex)", "Max Diff-Value", "ValueIDX", "Max Diff-Ratio", "RatioIDX");
#endif

    for (int i = 0; i < num_loops; i++) {
        if (is_selected(all_loops[i].name, all_loops[i].tags, &params)) {
            printf("%-14s | ", all_loops[i].name);
            time_function(all_loops[i].func, all_loops[i].arg);
        }
    }

    return EXIT_SUCCESS;
}
