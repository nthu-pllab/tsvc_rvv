
#include "common.h"
#include "array_defs.h"

#include <stdio.h>
#include <stdlib.h>
#include <malloc.h>
#include <string.h>
#include <time.h>
#include <stdbool.h>
#include <fcntl.h>    // open
#include <unistd.h>   // read, close (UNIX)

#include <float.h>    // for FLT_MAX
#include <math.h>

run_params_t params = {0};

void set_1d_array(real_t * arr, int length, real_t value, int stride);
void set_2d_array(real_t arr[LEN_2D][LEN_2D], real_t value, int stride);

void set_1d_array_random(real_t * arr, int length, int stride);
void set_2d_array_random(real_t arr[LEN_2D][LEN_2D], int stride);
void set_init_arrays();
void set_all_to_init_arrays();

enum {SET1D_RECIP_IDX = -1, SET1D_RECIP_IDX_SQ = -2};

real_t sum1d(real_t arr[LEN_1D]);
real_t sum2d(real_t arr[LEN_2D][LEN_2D]);

real_t sum_x();
real_t sum_a();
real_t sum_b();
real_t sum_c();
real_t sum_e();

real_t sum_half_xx();

real_t sum_a_aa();

real_t sum_aa();
real_t sum_bb();
real_t sum_cc();
real_t sum_xx();

real_t sum_aa_bb();

real_t sum_flat_2d_array();

real_t sum1d(real_t arr[LEN_1D]){
    real_t ret = 0.;
    for (int i = 0; i < LEN_1D; i++)
        ret += arr[i];
    return ret;
}

real_t sum2d(real_t arr[LEN_2D][LEN_2D]){
    real_t sum = 0.;
    for (int i = 0; i < LEN_2D; i++){
        for (int j = 0; j < LEN_2D; j++){
            sum += arr[i][j];
        }
    }

    return sum;
}

real_t sum_x()
{
    return sum1d(x);
}

real_t sum_xx()
{
    return sum1d(xx);
}

real_t sum_a()
{
    return sum1d(a);
}

real_t sum_b()
{
    return sum1d(b);
}

real_t sum_a_aa()
{
    return sum1d(a) + sum2d(aa);
}

real_t sum_c()
{
    return sum1d(c);
}

real_t sum_e()
{
    return sum1d(e);
}

real_t sum_aa()
{
    return sum2d(aa);
}

real_t sum_bb()
{
    return sum2d(bb);
}

real_t sum_aa_bb()
{
    return sum2d(aa) + sum2d(bb);
}

real_t sum_cc()
{
    return sum2d(cc);
}

real_t sum_half_xx()
{
    real_t temp = 00;

    for (int i = 0; i < LEN_1D/2; i++){
        temp += xx[i];
    }

    return temp;
}

real_t sum_flat_2d_array()
{
    real_t sum = 0.;

    for (int i = 0; i < LEN_2D*LEN_2D; i++){
        sum += flat_2d_array[i];
    }

    return sum;
}


void set_1d_array(real_t * arr, int length, real_t value, int stride)
{
    if (stride == SET1D_RECIP_IDX) {
        for (int i = 0; i < length; i++) {
            arr[i] = 1. / (real_t) (i+1);
        }
    } else if (stride == SET1D_RECIP_IDX_SQ) {
        for (int i = 0; i < length; i++) {
            arr[i] = 1. / (real_t) ((i+1) * (i+1));
        }
    } else {
        for (int i = 0; i < length; i += stride) {
            arr[i] = value;
        }
    }
}

void set_2d_array(real_t arr[LEN_2D][LEN_2D], real_t value, int stride)
{
    for (int i = 0; i < LEN_2D; i++) {
        set_1d_array(arr[i], LEN_2D, value, stride);
    }
}

void set_1d_array_random(real_t * arr, int length, int stride)
{
    // set each element to a random value in [0,1)

    //srand(seed); // set by caller
    for (int i = 0; i < length; i += stride) {
        arr[i] = (real_t) rand() / (real_t) RAND_MAX;
    }
}

void set_2d_array_random(real_t arr[LEN_2D][LEN_2D], int stride)
{
    // set each element to a random value in [0,1)

    //srand(seed); // set by caller
    for (int i = 0; i < LEN_2D; i++) {
        set_1d_array_random(arr[i], LEN_2D, stride);
    }
}

void set_init_arrays(){
    set_1d_array_random(flat_2d_array_init, LEN_2D*LEN_2D, 1);
    set_1d_array_random(a_init, LEN_1D, 1);
    set_1d_array_random(b_init, LEN_1D, 1);
    set_1d_array_random(c_init, LEN_1D, 1);
    set_1d_array_random(d_init, LEN_1D, 1);
    set_1d_array_random(e_init, LEN_1D, 1);
    set_1d_array_random(x_init, LEN_1D, 1);
    set_2d_array_random(aa_init, 1);
    set_2d_array_random(bb_init, 1);
    set_2d_array_random(cc_init, 1);
    set_2d_array_random(tt_init, 1);
}

void init(int** ip, real_t* s1, real_t* s2){
    xx = (real_t*) memalign(ARRAY_ALIGNMENT, LEN_1D*sizeof(real_t));
    *ip = (int *) memalign(ARRAY_ALIGNMENT, LEN_1D*sizeof(real_t));

    for (int i = 0; i < LEN_1D; i = i+5){
        (*ip)[i]   = (i+4);
        (*ip)[i+1] = (i+2);
        (*ip)[i+2] = (i);
        (*ip)[i+3] = (i+3);
        (*ip)[i+4] = (i+1);
    }
    
    unsigned int seed;
    //bool random_init;
    const run_params_t* p = &params;
    if (p->init_mode == INIT_DEFAULT) {
        //random_init = false;
        seed = -1; // not used for default initialization

        printf("Default initialization\n");
        set_1d_array(a, LEN_1D, 1.,1);
        set_1d_array(b, LEN_1D, 1.,1);
        set_1d_array(c, LEN_1D, 1.,1);
        set_1d_array(d, LEN_1D, 1.,1);
        set_1d_array(e, LEN_1D, 1.,1);
        set_1d_array(x, LEN_1D, 1.,1);
        set_2d_array(aa, 0.,SET1D_RECIP_IDX);
        set_2d_array(bb, 0.,SET1D_RECIP_IDX);
        set_2d_array(cc, 0.,SET1D_RECIP_IDX);
    }
    else if (p->init_mode == INIT_RANDOM) {
        //random_init = true;

        int fd = open("/dev/urandom", O_RDONLY);
        if (fd != -1) {
            // read a random unsigned int seed from /dev/urandom
            read(fd, &seed, sizeof(seed));
            close(fd);
        } else {
            // if /dev/urandom is not available, fall back to using the current time as the seed
            perror("Cannot open /dev/urandom, falling back to system time");
            seed = (unsigned int)time(NULL);
        }
        srand(seed);

        printf("Random seed initialization with seed: %u\n", seed);
        set_init_arrays();
    }
    else if (p->init_mode == INIT_CUSTOM) {
        //random_init = true;
        seed = p->init_seed;
        srand(seed);
        printf("Custom seed initialization with seed: %u\n", seed);
        set_init_arrays();
    }
    else {
        fprintf(stderr, "Invalid initialization mode '%c'. Use 'd' for default, 'r' for random seed, or 'c' for custom seed.\n", p->init_mode);
        exit(EXIT_FAILURE);
    }

    for (int i = 0; i < LEN_1D; i++) {
        indx[i] = (i+1) % 4+1;
    }

    *s1 = 1.0;
    *s2 = 2.0;
}

void set_all_to_init_arrays(){
    memcpy(flat_2d_array, flat_2d_array_init, sizeof(flat_2d_array));
    memcpy(x, x_init, sizeof(x));
    memcpy(a, a_init, sizeof(a));
    memcpy(b, b_init, sizeof(b));
    memcpy(c, c_init, sizeof(c));
    memcpy(d, d_init, sizeof(d));
    memcpy(e, e_init, sizeof(e));
    memcpy(aa, aa_init, sizeof(aa));
    memcpy(bb, bb_init, sizeof(bb));
    memcpy(cc, cc_init, sizeof(cc));
    memcpy(tt, tt_init, sizeof(tt));
}

int initialise_arrays(const char* name)
{
    if (params.init_mode == INIT_RANDOM || params.init_mode == INIT_CUSTOM) {
        // for simplicity, we set all arrays to their corresponding init arrays
        set_all_to_init_arrays();
        return 0;
    }

    real_t any=0.;
    real_t zero=0.;
    real_t half=.5;
    real_t one=1.;
    real_t two=2.;
    real_t small = .000001;
    int unit =1;
    int frac = SET1D_RECIP_IDX;
    int frac2 = SET1D_RECIP_IDX_SQ;

    if    (!strcmp(name, "s000")) {
      for (int i = 0; i < LEN_1D; i++) {
            a[i] = 1+i;
            b[i] = 2+i;
            c[i] = 3+i;
            d[i] = 4+i;
            e[i] = 5+i;
          }
    } else if (!strcmp(name, "s111")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
        set_1d_array(c, LEN_1D, any,frac2);
        set_1d_array(d, LEN_1D, any,frac2);
        set_1d_array(e, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s1111")) { // wcwang: same as s111, but some of the initialization seem redundant
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
        set_1d_array(c, LEN_1D, any,frac2);
        set_1d_array(d, LEN_1D, any,frac2);
        set_1d_array(e, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s112")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s1112")) { // wcwang
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s113")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s1113")) { // wcwang: same as s113
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s114")) {
        set_2d_array(aa, any,frac);
        set_2d_array(bb, any,frac2);
    } else if (!strcmp(name, "s115")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_2d_array(aa,small,unit);
        set_2d_array(bb,small,unit);
        set_2d_array(cc,small,unit);
    } else if (!strcmp(name, "s1115")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_2d_array(aa,small,unit);
        set_2d_array(bb,small,unit);
        set_2d_array(cc,small,unit);
    } else if (!strcmp(name, "s116")) {
        set_1d_array(a, LEN_1D, one,unit);
    } else if (!strcmp(name, "s118")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_2d_array(bb,small,unit);
    } else if (!strcmp(name, "s119")) {
        set_2d_array(aa, one,unit);
        set_2d_array(bb, any,frac2);
    } else if (!strcmp(name, "s1119")) {
        set_2d_array(aa, one,unit);
        set_2d_array(bb, any,frac2);
    } else if (!strcmp(name, "s121")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s122")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s123")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s124")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s125")) {
        set_1d_array(flat_2d_array, LEN_2D*LEN_2D,zero,unit);
        set_2d_array(aa, one,unit);
        set_2d_array(bb,half,unit);
        set_2d_array(cc, two,unit);
    } else if (!strcmp(name, "s126")) {
        set_2d_array(bb, one,unit);
        set_1d_array( flat_2d_array, LEN_2D*LEN_2D,any,frac);
        set_2d_array(cc, any,frac);
    } else if (!strcmp(name, "s127")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s128")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, two,unit);
        set_1d_array(c, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D, one,unit);
    } else if (!strcmp(name, "s131")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s132")) {
        set_2d_array(aa, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
    } else if (!strcmp(name, "s141")) {
        set_1d_array( flat_2d_array, LEN_2D*LEN_2D, one,unit);
        set_2d_array(bb, any,frac2);
    } else if (!strcmp(name, "s151")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s152")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D,zero,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s161")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array( &b[0], LEN_1D/2, one,2);
        set_1d_array( &b[1], LEN_1D/2,-one,2);
        set_1d_array(c, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s162")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
    } else if (!strcmp(name, "s171")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s172")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s173")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s174")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s175")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s176")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
    } else if (!strcmp(name, "s211")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s212")) {
        set_1d_array(a, LEN_1D, any,frac);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D, any,frac);
    } else if (!strcmp(name, "s1213")) {
        set_1d_array(a, LEN_1D, any,frac);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D, any,frac);
    } else if (!strcmp(name, "s221")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
    } else if (!strcmp(name, "s222")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, one,unit);
    } else if (!strcmp(name, "s231")) {
        set_2d_array(aa, one,unit);
        set_2d_array(bb, any,frac2);
    } else if (!strcmp(name, "s232")) {
        set_2d_array(aa, one,unit);
        set_2d_array(bb,zero,unit);
    } else if (!strcmp(name, "s233")) {
        set_2d_array(aa, any,frac);
        set_2d_array(bb, any,frac);
        set_2d_array(cc, any,frac);
    } else if (!strcmp(name, "s234")) {
        set_2d_array(aa, one,unit);
        set_2d_array(bb, any,frac);
        set_2d_array(cc, any,frac);
    } else if (!strcmp(name, "s235")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
        set_2d_array(aa, one,unit);
        set_2d_array(bb, any, frac2);
    } else if (!strcmp(name, "s241")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D, one,unit);
    } else if (!strcmp(name, "s242")) {
        set_1d_array(a, LEN_1D,small,unit);
        set_1d_array(b, LEN_1D,small,unit);
        set_1d_array(c, LEN_1D,small,unit);
        set_1d_array(d, LEN_1D,small,unit);
    } else if (!strcmp(name, "s243")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s244")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D,small,unit);
        set_1d_array(d, LEN_1D,small,unit);
    } else if (!strcmp(name, "s1244")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D,small,unit);
        set_1d_array(d, LEN_1D,small,unit);
    } else if (!strcmp(name, "s2244")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D,small,unit);
        set_1d_array(e, LEN_1D,small,unit);
    } else if (!strcmp(name, "s251")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s1251")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s2251")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s3251")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s252")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, one,unit);
    } else if (!strcmp(name, "s253")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D,small,unit);
        set_1d_array(c, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D, any,frac);
    } else if (!strcmp(name, "s254")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
    } else if (!strcmp(name, "s255")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
    } else if (!strcmp(name, "s256")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D, any,frac); // wcwang: d is used in s256 and s256_tuned, but not initialized by the original code.
        set_2d_array(aa, two,unit);
        set_2d_array(bb, one,unit);
    } else if (!strcmp(name, "s257")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_2d_array(aa, two,unit);
        set_2d_array(bb, one,unit);
    } else if (!strcmp(name, "s258")) {
        set_1d_array(a, LEN_1D, any,frac);
        set_1d_array(b, LEN_1D,zero,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D,zero,unit);
        set_2d_array(aa, any,frac);
    } else if (!strcmp(name, "s261")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
        set_1d_array(c, LEN_1D, any,frac2);
        set_1d_array(d, LEN_1D, one,unit);
    } else if (!strcmp(name, "s271")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
    } else if (!strcmp(name, "s272")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, two,unit);
    } else if (!strcmp(name, "s273")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D,small,unit);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s274")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s275")) {
        set_2d_array(aa, one,unit);
        set_2d_array(bb,small,unit);
        set_2d_array(cc,small,unit);
    } else if (!strcmp(name, "s2275")) {
        set_2d_array(aa, one,unit);
        set_2d_array(bb,small,unit);
        set_2d_array(cc,small,unit);
    } else if (!strcmp(name, "s276")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
    } else if (!strcmp(name, "s277")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array( b, LEN_1D/2, one,unit);
        set_1d_array( &b[LEN_1D/2], LEN_1D/2,-one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s278")) {
        set_1d_array( a, LEN_1D/2,-one,unit);
        set_1d_array( &a[LEN_1D/2], LEN_1D/2,one,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s279")) {
        set_1d_array( a, LEN_1D/2,-one,unit);
        set_1d_array( &a[LEN_1D/2], LEN_1D/2,one,unit);
//        set_1d_array(a, LEN_1D, -one,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s2710")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s2711")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
    } else if (!strcmp(name, "s2712")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
    } else if (!strcmp(name, "s281")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, one,unit);
    } else if (!strcmp(name, "s1281")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D, one,unit);
        set_1d_array(e, LEN_1D, one,unit);
        set_1d_array(x, LEN_1D, one,unit);
    } else if (!strcmp(name, "s291")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
    } else if (!strcmp(name, "s292")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
    } else if (!strcmp(name, "s293")) {
        set_1d_array(a, LEN_1D, any,frac);
    } else if (!strcmp(name, "s2101")) {
        set_2d_array(aa, one,unit);
        set_2d_array(bb, any,frac);
        set_2d_array(cc, any,frac);
    } else if (!strcmp(name, "s2102")) {
        set_2d_array(aa,zero,unit);
    } else if (!strcmp(name, "s2111")) {
        set_2d_array(aa, small,unit);
    } else if (!strcmp(name, "s311")) {
        set_1d_array(a, LEN_1D, any,frac);
    } else if (!strcmp(name, "s312")) {
        set_1d_array(a, LEN_1D,1.000001,unit);
    } else if (!strcmp(name, "s313")) {
        set_1d_array(a, LEN_1D, any,frac);
        set_1d_array(b, LEN_1D, any,frac);
    } else if (!strcmp(name, "s314")) {
        set_1d_array(a, LEN_1D, any,frac);
    } else if (!strcmp(name, "s315")) {
        set_1d_array(a, LEN_1D, any,frac);
    } else if (!strcmp(name, "s316")) {
        set_1d_array(a, LEN_1D, any,frac);
    } else if (!strcmp(name, "s317")) {
    } else if (!strcmp(name, "s318")) {
        set_1d_array(a, LEN_1D, any,frac);
        a[LEN_1D-1] = -two;
    } else if (!strcmp(name, "s319")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D,zero,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s3110")) {
        set_2d_array(aa, any,frac);
        aa[LEN_2D-1][LEN_2D-1] = two;
    } else if (!strcmp(name, "s13110")) {
        set_2d_array(aa, any,frac);
        aa[LEN_2D-1][LEN_2D-1] = two;
    } else if (!strcmp(name, "s3111")) {
        set_1d_array(a, LEN_1D, any,frac);
    } else if (!strcmp(name, "s3112")) {
        set_1d_array(a, LEN_1D, any,frac2);
        set_1d_array(b, LEN_1D,zero,unit);
    } else if (!strcmp(name, "s3113")) {
        set_1d_array(a, LEN_1D, any,frac);
        a[LEN_1D-1] = -two;
    } else if (!strcmp(name, "s321")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D,zero,unit);
    } else if (!strcmp(name, "s322")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D,zero,unit);
        set_1d_array(c, LEN_1D,zero,unit);
    } else if (!strcmp(name, "s323")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s331")) {
        set_1d_array(a, LEN_1D, any,frac);
        a[LEN_1D-1] = -one;
    } else if (!strcmp(name, "s332")) {
        set_1d_array(a, LEN_1D, any,frac2);
        a[LEN_1D-1] = two;
    } else if (!strcmp(name, "s341")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, any,frac);
    } else if (!strcmp(name, "s342")) {
        set_1d_array(a, LEN_1D, any,frac);
        set_1d_array(b, LEN_1D, any,frac);
    } else if (!strcmp(name, "s343")) {
        set_2d_array(aa, any,frac);
        set_2d_array(bb, one,unit);
    } else if (!strcmp(name, "s351")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, one,unit);
        c[0] = 1.;
    } else if (!strcmp(name, "s352")) {
        set_1d_array(a, LEN_1D, any,frac);
        set_1d_array(b, LEN_1D, any,frac);
    } else if (!strcmp(name, "s353")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, one,unit);
        c[0] = 1.;
    } else if (!strcmp(name, "s411")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
    } else if (!strcmp(name, "s412")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
    } else if (!strcmp(name, "s413")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s414")) {
        set_2d_array(aa, one,unit);
        set_2d_array(bb, any,frac);
        set_2d_array(cc, any,frac);
    } else if (!strcmp(name, "s415")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
        a[LEN_1D-1] = -one;
    } else if (!strcmp(name, "s421")) {
        set_1d_array(a, LEN_1D, any,frac2);
        set_1d_array(flat_2d_array, LEN_1D, one, unit);
    } else if (!strcmp(name, "s422")) {
        /* //Original code:
        set_1d_array(flat_2d_array, LEN_1D,one,unit); // wcwang: this line is redundant
        set_1d_array(a, LEN_1D, any,frac2);
        set_1d_array(flat_2d_array, LEN_1D, zero, unit);
        */
        // wcwang: this guarantee consistent checksums for different loop sets to test
        set_1d_array(a, LEN_1D, any,frac2);
        set_1d_array(&flat_2d_array[0], 8, zero, unit);
        set_1d_array(&flat_2d_array[LEN_1D], LEN_1D, zero, unit);
        set_1d_array(&flat_2d_array[8], LEN_1D, one, unit); // wcwang: s422 start to read flat_2d_array from the 9th element
    } else if (!strcmp(name, "s1421")) {
        set_1d_array(b, LEN_1D, one, unit);
    } else if (!strcmp(name, "s423")) {
        /* // original code
        set_1d_array(flat_2d_array, LEN_1D,zero,unit);
        set_1d_array(a, LEN_1D, any,frac2);
        set_1d_array(flat_2d_array, LEN_1D, one, unit);
        */
        // wcwang
        set_1d_array(a, LEN_1D, any,frac2);
        set_1d_array(flat_2d_array, 65536, zero, unit);
        set_1d_array(flat_2d_array + 64, LEN_1D - 1, one, unit);
    } else if (!strcmp(name, "s424")) {
        set_1d_array(flat_2d_array, LEN_1D,one,unit);
        set_1d_array(a, LEN_1D, any,frac2);
        set_1d_array(flat_2d_array, LEN_1D, zero, unit);
    } else if (!strcmp(name, "s431")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s432")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s441")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(&d[0],             LEN_1D/3  , -one,unit);
        set_1d_array(&d[LEN_1D/3],      LEN_1D/3  , zero,unit);
        set_1d_array(&d[(2*LEN_1D/3)],  LEN_1D/3+1, one,unit);
    } else if (!strcmp(name, "s442")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
    } else if (!strcmp(name, "s443")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
    } else if (!strcmp(name, "s451")) {
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
    } else if (!strcmp(name, "s452")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D,small,unit);
    } else if (!strcmp(name, "s453")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s471")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, one,unit);
        set_1d_array(d, LEN_1D, any,frac);
        set_1d_array(e, LEN_1D, any,frac);
        set_1d_array(x, LEN_1D, zero, unit);
    } else if (!strcmp(name, "s481")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
    } else if (!strcmp(name, "s482")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
    } else if (!strcmp(name, "s491")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
    } else if (!strcmp(name, "s4112")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
    } else if (!strcmp(name, "s4113")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac2);
    } else if (!strcmp(name, "s4114")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
    } else if (!strcmp(name, "s4115")) {
        set_1d_array(a, LEN_1D, any,frac);
        set_1d_array(b, LEN_1D, any,frac);
    } else if (!strcmp(name, "s4116")) {
        set_1d_array(a, LEN_1D, any,frac);
        set_2d_array(aa, any,frac);
    } else if (!strcmp(name, "s4117")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D, any,frac);
        set_1d_array(d, LEN_1D, any,frac);
    } else if (!strcmp(name, "s4121")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
    } else if (!strcmp(name, "va")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "vag")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "vas")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "vif")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "vpv")) {
        set_1d_array(a, LEN_1D,zero,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "vtv")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, one,unit);
    } else if (!strcmp(name, "vpvtv")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, any,frac);
    } else if (!strcmp(name, "vpvts")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, any,frac2);
    } else if (!strcmp(name, "vpvpv")) {
        set_1d_array(a, LEN_1D, any,frac2);
        set_1d_array(b, LEN_1D, one,unit);
        set_1d_array(c, LEN_1D,-one,unit);
    } else if (!strcmp(name, "vtvtv")) {
        set_1d_array(a, LEN_1D, one,unit);
        set_1d_array(b, LEN_1D, two,unit);
        set_1d_array(c, LEN_1D,half,unit);
    } else if (!strcmp(name, "vsumr")) {
        set_1d_array(a, LEN_1D, any,frac);
    } else if (!strcmp(name, "vdotr")) {
        set_1d_array(a, LEN_1D, any,frac);
        set_1d_array(b, LEN_1D, any,frac);
    } else if (!strcmp(name, "vbor")) {
        set_1d_array(a, LEN_1D, any,frac);
        set_1d_array(b, LEN_1D, any,frac);
        set_1d_array(c, LEN_1D, one,frac);
        set_1d_array(d, LEN_1D, two,frac);
        set_1d_array(e, LEN_1D,half,frac);
        set_2d_array(aa, any,frac);
    } else {
        //printf("**initialise_arrays(): Unknown test name \"%s\"**\n", name); // wcwang
    }

    return 0;
}

// Flag to enable MaxDV printing.
bool print_MaxDV = false;

// Variables to store the maximum difference value.
real_t MaxDV=0.0;
int MaxDV_index=0;
int MaxDV_arr_index=NUM_ARRAYS;
real_t MaxDV_ratio=0.0;
int MaxDV_ratio_index=0;
int MaxDV_ratio_arr_index=NUM_ARRAYS;

// Array buffers for MaxDV
real_t flat_2d_array_MaxDV[LEN_2D*LEN_2D];
real_t x_MaxDV[LEN_1D];
real_t a_MaxDV[LEN_1D],b_MaxDV[LEN_1D],c_MaxDV[LEN_1D],d_MaxDV[LEN_1D],e_MaxDV[LEN_1D],
                                   aa_MaxDV[LEN_2D][LEN_2D],bb_MaxDV[LEN_2D][LEN_2D],cc_MaxDV[LEN_2D][LEN_2D],tt_MaxDV[LEN_2D][LEN_2D];
int indx_MaxDV[LEN_1D];
real_t* xx_MaxDV;
real_t* yy_MaxDV;

void MaxDV_save_arrays(const unsigned int mask)
{
    if (mask & ARRAY_FLAT_2D_ARRAY) {
        memcpy(flat_2d_array_MaxDV, flat_2d_array, sizeof(flat_2d_array));
    }
    if (mask & ARRAY_X) {
        memcpy(x_MaxDV, x, sizeof(x));
    }
    if (mask & ARRAY_A) {
        memcpy(a_MaxDV, a, sizeof(a));
    }
    if (mask & ARRAY_B) {
        memcpy(b_MaxDV, b, sizeof(b));
    }
    if (mask & ARRAY_C) {
        memcpy(c_MaxDV, c, sizeof(c));
    }
    if (mask & ARRAY_D) {
        memcpy(d_MaxDV, d, sizeof(d));
    }
    if (mask & ARRAY_E) {
        memcpy(e_MaxDV, e, sizeof(e));
    }
    if (mask & ARRAY_AA) {
        memcpy(aa_MaxDV, aa, sizeof(aa));
    }
    if (mask & ARRAY_BB) {
        memcpy(bb_MaxDV, bb, sizeof(bb));
    }
    if (mask & ARRAY_CC) {
        memcpy(cc_MaxDV, cc, sizeof(cc));
    }
    if (mask & ARRAY_TT) {
        memcpy(tt_MaxDV, tt, sizeof(tt));
    }
    if (mask & ARRAY_INDX) {
        memcpy(indx_MaxDV, indx, sizeof(indx));
    }
    if (mask & ARRAY_XX) {
        xx_MaxDV = xx;
    }
    if (mask & ARRAY_YY) {
        yy_MaxDV = yy;
    }
}

// Find maximum difference value of two arrays
real_t calc_max_diff(const real_t* arr1, const real_t* arr2, size_t size)
{
    real_t max_diff = 0.0;
    for (size_t i = 0; i < size; i++) {
        real_t diff = fabs(arr1[i] - arr2[i]);
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_index = i;
        }
    }
    return max_diff;
}
// Find maximum difference ratio of two arrays. This resovles the issue of different scales of different arrays, and provides a more meaningful error metric for some cases.
real_t calc_max_diff_ratio(const real_t* arr1, const real_t* arr2, size_t size)
{
    // arr1: target array
    // arr2: reference array (buffer)
    real_t max_diff_ratio = 0.0;
    for (size_t i = 0; i < size; i++) {
        real_t diff = fabs(arr1[i] - arr2[i]);
        real_t ratio = (fabs(arr2[i]) > 1e-10) ? diff / fabs(arr2[i]) : diff; // Avoid division by zero
        if (ratio > max_diff_ratio) {
            max_diff_ratio = ratio;
            MaxDV_ratio_index = i;
        }
    }
    return max_diff_ratio;
}

real_t MaxDV_compute_error(const unsigned int mask)
{
    real_t max_diff = 0.0;
    MaxDV_arr_index = NUM_ARRAYS; // Reset to an invalid index before checking
    if (mask & ARRAY_FLAT_2D_ARRAY) {
        real_t diff = calc_max_diff(flat_2d_array, flat_2d_array_MaxDV, sizeof(flat_2d_array) / sizeof(real_t));
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_arr_index = FLAT_2D_ARRAY_NameIDX; // Index for flat_2d_array
        }
    }
    if (mask & ARRAY_X) {
        real_t diff = calc_max_diff(x, x_MaxDV, sizeof(x) / sizeof(real_t));
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_arr_index = X_NameIDX; // Index for x
        }
    }
    if (mask & ARRAY_A) {
        real_t diff = calc_max_diff(a, a_MaxDV, sizeof(a) / sizeof(real_t));
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_arr_index = A_NameIDX; // Index for a
        }
    }
    if (mask & ARRAY_B) {
        real_t diff = calc_max_diff(b, b_MaxDV, sizeof(b) / sizeof(real_t));
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_arr_index = B_NameIDX; // Index for b
        }
    }
    if (mask & ARRAY_C) {
        real_t diff = calc_max_diff(c, c_MaxDV, sizeof(c) / sizeof(real_t));
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_arr_index = C_NameIDX; // Index for c
        }
    }
    if (mask & ARRAY_D) {
        real_t diff = calc_max_diff(d, d_MaxDV, sizeof(d) / sizeof(real_t));
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_arr_index = D_NameIDX; // Index for d
        }
    }
    if (mask & ARRAY_E) {
        real_t diff = calc_max_diff(e, e_MaxDV, sizeof(e) / sizeof(real_t));
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_arr_index = E_NameIDX; // Index for e
        }
    }
    if (mask & ARRAY_AA) {
        real_t diff = calc_max_diff(&aa[0][0], &aa_MaxDV[0][0], sizeof(aa) / sizeof(real_t));
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_arr_index = AA_NameIDX; // Index for aa
        }
    }
    if (mask & ARRAY_BB) {
        real_t diff = calc_max_diff(&bb[0][0], &bb_MaxDV[0][0], sizeof(bb) / sizeof(real_t));
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_arr_index = BB_NameIDX; // Index for bb
        }
    }
    if (mask & ARRAY_CC) {
        real_t diff = calc_max_diff(&cc[0][0], &cc_MaxDV[0][0], sizeof(cc) / sizeof(real_t));
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_arr_index = CC_NameIDX; // Index for cc
        }
    }
    if (mask & ARRAY_TT) {
        real_t diff = calc_max_diff(&tt[0][0], &tt_MaxDV[0][0], sizeof(tt) / sizeof(real_t));
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_arr_index = TT_NameIDX; // Index for tt
        }
    }
    if (mask & ARRAY_INDX) {
        // For integer arrays, we can directly compare values instead of calculating differences
        for (size_t i = 0; i < sizeof(indx) / sizeof(int); i++) {
            if (indx[i] != indx_MaxDV[i]) {
                // If there's a mismatch, we can set max_diff to a large value to indicate an error
                max_diff = FLT_MAX; // or any value greater than the acceptable threshold
                MaxDV_arr_index = INDX_NameIDX; // Index for indx
                break;
            }
        }
    }
    if (mask & ARRAY_XX) {
        real_t diff = calc_max_diff(xx_MaxDV, xx, LEN_1D);
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_arr_index = XX_NameIDX; // Index for xx
        }
    }
    if (mask & ARRAY_YY) {
        real_t diff = calc_max_diff(yy_MaxDV, yy, LEN_1D);
        if (diff > max_diff) {
            max_diff = diff;
            MaxDV_arr_index = YY_NameIDX; // Index for yy
        }
    }

    return max_diff;
}
real_t MaxDV_compute_error_ratio(const unsigned int mask)
{
    real_t max_diff_ratio = 0.0;
    MaxDV_ratio_arr_index = NUM_ARRAYS; // Reset to an invalid index before checking
    if (mask & ARRAY_FLAT_2D_ARRAY) {
        real_t diff_ratio = calc_max_diff_ratio(flat_2d_array, flat_2d_array_MaxDV, sizeof(flat_2d_array) / sizeof(real_t));
        if (diff_ratio > max_diff_ratio) {
            max_diff_ratio = diff_ratio;
            MaxDV_ratio_arr_index = FLAT_2D_ARRAY_NameIDX; // Index for flat_2d_array
        }
    }
    if (mask & ARRAY_X) {
        real_t diff_ratio = calc_max_diff_ratio(x, x_MaxDV, sizeof(x) / sizeof(real_t));
        if (diff_ratio > max_diff_ratio) {
            max_diff_ratio = diff_ratio;
            MaxDV_ratio_arr_index = X_NameIDX; // Index for x
        }
    }
    if (mask & ARRAY_A) {
        real_t diff_ratio = calc_max_diff_ratio(a, a_MaxDV, sizeof(a) / sizeof(real_t));
        if (diff_ratio > max_diff_ratio) {
            max_diff_ratio = diff_ratio;
            MaxDV_ratio_arr_index = A_NameIDX; // Index for a
        }
    }
    if (mask & ARRAY_B) {
        real_t diff_ratio = calc_max_diff_ratio(b, b_MaxDV, sizeof(b) / sizeof(real_t));
        if (diff_ratio > max_diff_ratio) {
            max_diff_ratio = diff_ratio;
            MaxDV_ratio_arr_index = B_NameIDX; // Index for b
        }
    }
    if (mask & ARRAY_C) {
        real_t diff_ratio = calc_max_diff_ratio(c, c_MaxDV, sizeof(c) / sizeof(real_t));
        if (diff_ratio > max_diff_ratio) {
            max_diff_ratio = diff_ratio;
            MaxDV_ratio_arr_index = C_NameIDX; // Index for c
        }
    }
    if (mask & ARRAY_D) {
        real_t diff_ratio = calc_max_diff_ratio(d, d_MaxDV, sizeof(d) / sizeof(real_t));
        if (diff_ratio > max_diff_ratio) {
            max_diff_ratio = diff_ratio;
            MaxDV_ratio_arr_index = D_NameIDX; // Index for d
        }
    }
    if (mask & ARRAY_E) {
        real_t diff_ratio = calc_max_diff_ratio(e, e_MaxDV, sizeof(e) / sizeof(real_t));
        if (diff_ratio > max_diff_ratio) {
            max_diff_ratio = diff_ratio;
            MaxDV_ratio_arr_index = E_NameIDX; // Index for e
        }
    }
    if (mask & ARRAY_AA) {
        real_t diff_ratio = calc_max_diff_ratio(&aa[0][0], &aa_MaxDV[0][0], sizeof(aa) / sizeof(real_t));
        if (diff_ratio > max_diff_ratio) {
            max_diff_ratio = diff_ratio;
            MaxDV_ratio_arr_index = AA_NameIDX; // Index for aa
        }
    }
    if (mask & ARRAY_BB) {
        real_t diff_ratio = calc_max_diff_ratio(&bb[0][0], &bb_MaxDV[0][0], sizeof(bb) / sizeof(real_t));
        if (diff_ratio > max_diff_ratio) {
            max_diff_ratio = diff_ratio;
            MaxDV_ratio_arr_index = BB_NameIDX; // Index for bb
        }
    }
    if (mask & ARRAY_CC) {
        real_t diff_ratio = calc_max_diff_ratio(&cc[0][0], &cc_MaxDV[0][0], sizeof(cc) / sizeof(real_t));
        if (diff_ratio > max_diff_ratio) {
            max_diff_ratio = diff_ratio;
            MaxDV_ratio_arr_index = CC_NameIDX; // Index for cc
        }
    }
    if (mask & ARRAY_TT) {
        real_t diff_ratio = calc_max_diff_ratio(&tt[0][0], &tt_MaxDV[0][0], sizeof(tt) / sizeof(real_t));
        if (diff_ratio > max_diff_ratio) {
            max_diff_ratio = diff_ratio;
            MaxDV_ratio_arr_index = TT_NameIDX; // Index for tt
        }
    }
    if (mask & ARRAY_INDX) {
        // For integer arrays, we can directly compare values instead of calculating differences
        for (size_t i = 0; i < sizeof(indx) / sizeof(int); i++) {
            if (indx[i] != indx_MaxDV[i]) {
                // If there's a mismatch, we can set max_diff_ratio to a large value to indicate an error
                max_diff_ratio = FLT_MAX; // or any value greater than the acceptable threshold
                MaxDV_ratio_arr_index = INDX_NameIDX; // Index for indx
                break;
            }
        }
    }
    if (mask & ARRAY_XX) {
        real_t diff_ratio = calc_max_diff_ratio(xx_MaxDV, xx, LEN_1D);
        if (diff_ratio > max_diff_ratio) {
            max_diff_ratio = diff_ratio;
            MaxDV_ratio_arr_index = XX_NameIDX; // Index for xx
        }
    }
    if (mask & ARRAY_YY) {
        real_t diff_ratio = calc_max_diff_ratio(yy_MaxDV, yy, LEN_1D);
        if (diff_ratio > max_diff_ratio) {
            max_diff_ratio = diff_ratio;
            MaxDV_ratio_arr_index = YY_NameIDX; // Index for yy
        }
    }

    return max_diff_ratio;
}

real_t calc_checksum(const char * name)
{
    if (!strcmp(name, "s000")) {
        return sum_a();
    } else if (!strcmp(name, "s111")) {
        return sum_a();
    } else if (!strcmp(name, "s1111")) {
        return sum_a();
    } else if (!strcmp(name, "s112")) {
        return sum_a();
    } else if (!strcmp(name, "s1112")) {
        return sum_a();
    } else if (!strcmp(name, "s113")) {
        return sum_a();
    } else if (!strcmp(name, "s1113")) {
        return sum_a();
    } else if (!strcmp(name, "s114")) {
        return sum_aa();
    } else if (!strcmp(name, "s115")) {
        return sum_a();
    } else if (!strcmp(name, "s1115")) {
        return sum_aa();
    } else if (!strcmp(name, "s116")) {
        return sum_a();
    } else if (!strcmp(name, "s118")) {
        return sum_a();
    } else if (!strcmp(name, "s119")) {
        return sum_aa();
    } else if (!strcmp(name, "s1119")) {
        return sum_aa();
    } else if (!strcmp(name, "s121")) {
        return sum_a();
    } else if (!strcmp(name, "s122")) {
        return sum_a();
    } else if (!strcmp(name, "s123")) {
        return sum_a();
    } else if (!strcmp(name, "s124")) {
        return sum_a();
    } else if (!strcmp(name, "s125")) {
        return sum_flat_2d_array();
    } else if (!strcmp(name, "s126")) {
        return sum_bb();
    } else if (!strcmp(name, "s127")) {
        return sum_a();
    } else if (!strcmp(name, "s128")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s131")) {
        return sum_a();
    } else if (!strcmp(name, "s132")) {
        return sum_aa();
    } else if (!strcmp(name, "s141")) {
        return sum_flat_2d_array();
    } else if (!strcmp(name, "s151")) {
        return sum_a();
    } else if (!strcmp(name, "s152")) {
        return sum_a();
    } else if (!strcmp(name, "s161")) {
        return sum_a() + sum_c();
    } else if (!strcmp(name, "s1161")) {
        return sum_a() + sum_c();
    } else if (!strcmp(name, "s162")) {
        return sum_a();
    } else if (!strcmp(name, "s171")) {
        return sum_a();
    } else if (!strcmp(name, "s172")) {
        return sum_a();
    } else if (!strcmp(name, "s173")) {
        return sum_a();
    } else if (!strcmp(name, "s174")) {
        return sum_a();
    } else if (!strcmp(name, "s175")) {
        return sum_a();
    } else if (!strcmp(name, "s176")) {
        return sum_a();
    } else if (!strcmp(name, "s211")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s212")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s1213")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s221")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s1221")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s222")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s231")) {
        return sum_aa();
    } else if (!strcmp(name, "s232")) {
        return sum_aa();
    } else if (!strcmp(name, "s1232")) {
        return sum_aa();
    } else if (!strcmp(name, "s233")) {
        return sum_aa_bb();
    } else if (!strcmp(name, "s2233")) {
        return sum_aa_bb();
    } else if (!strcmp(name, "s235")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s241")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s242")) {
        return sum_a();
    } else if (!strcmp(name, "s243")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s244")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s1244")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s2244")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s251")) {
        return sum_a();
    } else if (!strcmp(name, "s1251")) {
        return sum_a();
    } else if (!strcmp(name, "s2251")) {
        return sum_a();
    } else if (!strcmp(name, "s3251")) {
        return sum_a();
    } else if (!strcmp(name, "s252")) {
        return sum_a();
    } else if (!strcmp(name, "s253")) {
        return sum_a() + sum_c();
    } else if (!strcmp(name, "s254")) {
        return sum_a();
    } else if (!strcmp(name, "s255")) {
        return sum_a();
    } else if (!strcmp(name, "s256")) {
        return sum_a_aa();
    } else if (!strcmp(name, "s257")) {
        return sum_a_aa();
    } else if (!strcmp(name, "s258")) {
        return sum_b() + sum_e();
    } else if (!strcmp(name, "s261")) {
        return sum_a() + sum_c();
    } else if (!strcmp(name, "s271")) {
        return sum_a();
    } else if (!strcmp(name, "s272")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s273")) {
        return sum_a() + sum_b() + sum_c();
    } else if (!strcmp(name, "s274")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s275")) {
        return sum_aa();
    } else if (!strcmp(name, "s2275")) {
        return sum_aa();
    } else if (!strcmp(name, "s276")) {
        return sum_a();
    } else if (!strcmp(name, "s277")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s278")) {
        return sum_a() + sum_b() + sum_c();
    } else if (!strcmp(name, "s279")) {
        return sum_a() + sum_b() + sum_c();
    } else if (!strcmp(name, "s1279")) {
        return sum_a() + sum_b() + sum_c();
    } else if (!strcmp(name, "s2710")) {
        return sum_a() + sum_b() + sum_c();
    } else if (!strcmp(name, "s2711")) {
        return sum_a();
    } else if (!strcmp(name, "s2712")) {
        return sum_a();
    } else if (!strcmp(name, "s281")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s1281")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s291")) {
        return sum_a();
    } else if (!strcmp(name, "s292")) {
        return sum_a();
    } else if (!strcmp(name, "s293")) {
        return sum_a();
    } else if (!strcmp(name, "s2101")) {
        return sum_aa();
    } else if (!strcmp(name, "s2102")) {
        return sum_aa();
    } else if (!strcmp(name, "s2111")) {
        return sum_aa();
    } else if (!strcmp(name, "s311")) {
        return sum_a();
    } else if (!strcmp(name, "s31111")) {
        return sum_a();
    } else if (!strcmp(name, "s321")) {
        return sum_a();
    } else if (!strcmp(name, "s322")) {
        return sum_a();
    } else if (!strcmp(name, "s323")) {
        return sum_a() + sum_b();
    } else if (!strcmp(name, "s341")) {
        return sum_a();
    } else if (!strcmp(name, "s342")) {
        return sum_a();
    } else if (!strcmp(name, "s343")) {
        return sum_flat_2d_array();
    } else if (!strcmp(name, "s351")) {
        return sum_a();
    } else if (!strcmp(name, "s1351")) {
        return sum_a();
    } else if (!strcmp(name, "s353")) {
        return sum_a();
    } else if (!strcmp(name, "s421")) {
        return sum_xx();
    } else if (!strcmp(name, "s1421")) {
        return sum_half_xx();
    } else if (!strcmp(name, "s422")) {
        return sum_xx();
    } else if (!strcmp(name, "s423")) {
        return sum_flat_2d_array();
    } else if (!strcmp(name, "s424")) {
        return sum_xx();
    } else if (!strcmp(name, "s431")) {
        return sum_a();
    } else if (!strcmp(name, "s441")) {
        return sum_a();
    } else if (!strcmp(name, "s442")) {
        return sum_a();
    } else if (!strcmp(name, "s443")) {
        return sum_a();
    } else if (!strcmp(name, "s451")) {
        return sum_a();
    } else if (!strcmp(name, "s452")) {
        return sum_a();
    } else if (!strcmp(name, "s453")) {
        return sum_a();
    } else if (!strcmp(name, "s471")) {
        return sum_x() + sum_b();
    } else if (!strcmp(name, "s481")) {
        return sum_a();
    } else if (!strcmp(name, "s482")) {
        return sum_a();
    } else if (!strcmp(name, "s491")) {
        return sum_a();
    } else if (!strcmp(name, "s4112")) {
        return sum_a();
    } else if (!strcmp(name, "s4113")) {
        return sum_a();
    } else if (!strcmp(name, "s4114")) {
        return sum_a();
    } else if (!strcmp(name, "s4117")) {
        return sum_a();
    } else if (!strcmp(name, "s4121")) {
        return sum_a();
    } else if (!strcmp(name, "va")) {
        return sum_a();
    } else if (!strcmp(name, "vag")) {
        return sum_a();
    } else if (!strcmp(name, "vas")) {
        return sum_a();
    } else if (!strcmp(name, "vif")) {
        return sum_a();
    } else if (!strcmp(name, "vpv")) {
        return sum_a();
    } else if (!strcmp(name, "vtv")) {
        return sum_a();
    } else if (!strcmp(name, "vpvtv")) {
        return sum_a();
    } else if (!strcmp(name, "vpvts")) {
        return sum_a();
    } else if (!strcmp(name, "vpvpv")) {
        return sum_a();
    } else if (!strcmp(name, "vtvtv")) {
        return sum_a();
    } else if (!strcmp(name, "vsumr")) {
        return sum_a();
    } else if (!strcmp(name, "vbor")) {
        return sum_x();
    } else {
        fprintf(stderr, "Unknown function name passed to calc_checksum: %s\n", name);
        exit(1);
    }
}

static const struct { unsigned int flag; const char *name; } tag_names[] = {
    { LINEAR_DEPENDENCE,    "linear_dependence"    },
    { INDUCTION_VARIABLE,   "induction_variable"   },
    { GLOBAL_DATA_FLOW,     "global_data_flow"     },
    { CONTROL_FLOW,         "control_flow"         },
    { SYMBOLICS,            "symbolics"            },
    { STATEMENT_REORDERING, "statement_reordering" },
    { LOOP_RESTRUCTURING,   "loop_restructuring"   },
    { NODE_SPLITTING,       "node_splitting"       },
    { EXPANSION,            "expansion"            },
    { CROSSING_THRESHOLDS,  "crossing_thresholds"  },
    { REDUCTIONS,           "reductions"           },
    { RECURRENCES,          "recurrences"          },
    { SEARCHING,            "searching"            },
    { PACKING,              "packing"              },
    { LOOP_REROLLING,       "loop_rerolling"       },
    { EQUIVALENCING,        "equivalencing"        },
    { INDIRECT_ADDRESSING,  "indirect_addressing"  },
    { CONTROL_LOOPS,        "control_loops"        },
    { TUNED,                "tuned"                },
};
#define NUM_TAGS (int)(sizeof(tag_names) / sizeof(tag_names[0]))

//run_params_t parse_args(int argc, char **argv)
void parse_args(int argc, char **argv)
{
    //run_params_t p = {0};
    run_params_t* p = &params; // wcwang: use global variable to avoid returning struct by value
    p->init_mode = INIT_DEFAULT; // wcwang: default initialization mode

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--list") == 0) {
            p->list_only = 1;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Usage: %s [--list] [--help] [loop ...] [--tag=tag,...]\n\n", argv[0]);
            printf("  loop                 Run specific loop(s) by name (e.g. s000 s111)\n");
            printf("  --list               List selected loops without running them\n");
            printf("  --tag=tag,...        Run loops matching any of the given tags\n");
            printf("  --help, -h           Show this help\n");
            printf("  --init_mode=MODE     Specify initialization mode (default, random_seed, custom_seed=SEED)\n\n");
            printf("Available tags:\n");
            for (int t = 0; t < NUM_TAGS; t++)
                printf("  %s\n", tag_names[t].name);
            exit(0);
        } else if (strncmp(argv[i], "--tag=", 6) == 0) {
            char buf[256];
            strncpy(buf, argv[i] + 6, sizeof(buf) - 1);
            buf[sizeof(buf) - 1] = '\0';
            char *tok = strtok(buf, ",");
            while (tok) {
                int found = 0;
                for (int t = 0; t < NUM_TAGS; t++) {
                    if (strcmp(tok, tag_names[t].name) == 0) {
                        p->tag_mask |= tag_names[t].flag;
                        found = 1;
                        break;
                    }
                }
                if (!found) {
                    fprintf(stderr, "Unknown tag: %s\n", tok);
                    exit(1);
                }
                tok = strtok(NULL, ",");
            }
        } else if (strncmp(argv[i], "--init_mode=", 12) == 0) { // wcwang: new option to specify initialization mode
            char *mode_str = argv[i] + 12;
            if (strncmp(mode_str, "default", 7) == 0) {
                if (mode_str[7] != '\0') {
                    fprintf(stderr, "Invalid default init mode format (should be --init_mode=default)\n");
                    exit(1);
                }
                p->init_mode = INIT_DEFAULT;
                printf("Default init mode selected\n");
            } else if (strncmp(mode_str, "random_seed", 11) == 0) {
                if (mode_str[11] != '\0') {
                    fprintf(stderr, "Invalid random seed init mode format (should be --init_mode=random_seed)\n");
                    exit(1);
                }
                p->init_mode = INIT_RANDOM;
                printf("Random seed init mode selected\n");
            } else if (strncmp(mode_str, "custom_seed", 11) == 0) {
                if (mode_str[11] != '=') {
                    fprintf(stderr, "Invalid custom seed init mode format (should be --init_mode=custom_seed=SEED)\n");
                    exit(1);
                }
                p->init_mode = INIT_CUSTOM;
                int items_parsed = sscanf(mode_str + 12, "%20u%c", &p->init_seed, &(char){0});
                if (items_parsed != 1) {
                    fprintf(stderr, "Invalid seed value for custom seed init mode (should be an unsigned integer in decimal with max 20 characters)\n");
                    exit(1);
                }
                printf("Custom seed init mode selected with seed: %u\n", p->init_seed);
            } else {
                fprintf(stderr, "Unknown init mode: %s\n", mode_str);
                exit(1);
            }
        } else if (argv[i][0] != '-') {
            if (p->loop_count >= MAX_LOOP_SELECTION) {
                fprintf(stderr, "Too many loops specified (max %d)\n", MAX_LOOP_SELECTION);
                exit(1);
            }
            p->loop_names[p->loop_count++] = argv[i];
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            exit(1);
        }
    }

    //return *p;
}

int is_selected(const char *name, unsigned int tags, const run_params_t *p)
{
    if (p->loop_count == 0 && p->tag_mask == 0)
        return 1;

    for (int i = 0; i < p->loop_count; i++)
        if (strcmp(name, p->loop_names[i]) == 0)
            return 1;

    if (p->tag_mask && (tags & p->tag_mask))
        return 1;

    return 0;
}
