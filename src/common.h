#ifndef TSVC_COMMON_HDR
#define TSVC_COMMON_HDR

#ifdef CHECK_FAST
/* Fast vectorization-capability checking (simulation): reduced iteration count + array sizes so every
   spike run is cheap. Verdict-preserving vs full size (verified). LEN_1D must stay divisible by 5
   (the ip[] init strides by 5). Build the checker/sim workflow with -DCHECK_FAST. */
#define iterations 1
#define LEN_1D 8000
#define LEN_2D 256
#else
/* Original TSVC_2 sizes (upstream iterations = 100000; we run simulation at 1 via CHECK_FAST). */
#define iterations 100000
#define LEN_1D 32000
#define LEN_2D 256
#endif
#define BENCH_ITERS(scale, divide_by) \
    ((scale) * (iterations / (divide_by)) < 1 ? 1 : (scale) * (iterations / (divide_by)))

#ifdef SIMULATOR
#include <stdint.h>
#include <sys/time.h> // should remove after migration

struct args_t {
    uint64_t c1;
    uint64_t c2;
    struct timeval t1; // should remove after migration
    struct timeval t2; // should remove after migration
    void * __restrict__ arg_info;
};

static inline uint64_t read_instret(void) {
    uint64_t val;
    __asm__ volatile("csrr %0, instret" : "=r"(val));
    return val;
}

/* Cycle counter (rdcycle) = the real cost metric on vector hardware: `instret`
   counts a vector op as 1 regardless of VL/LMUL, so it undercounts vector cost.
   `instret` stays the default (microarch-neutral WORK metric); build with
   -DUSE_CYCLE to benchmark in CYCLES instead.
   NOTE: RISC-V Linux may disable userspace `cycle`/`instret` reads (side-channel);
   enable the kernel userspace-counter access (or use perf_event) on the board. */
static inline uint64_t read_cycle(void) {
    uint64_t val;
    __asm__ volatile("csrr %0, cycle" : "=r"(val));
    return val;
}

#ifdef USE_CYCLE
#define BENCH_START(args) ((args)->c1 = read_cycle())
#define BENCH_STOP(args)  ((args)->c2 = read_cycle())
#else
#define BENCH_START(args) ((args)->c1 = read_instret())
#define BENCH_STOP(args)  ((args)->c2 = read_instret())
#endif

#else /* !SIMULATOR */

#include <sys/time.h>

struct args_t {
    struct timeval t1;
    struct timeval t2;
    void * __restrict__ arg_info;
};

#define BENCH_START(args) gettimeofday(&(args)->t1, NULL)
#define BENCH_STOP(args) gettimeofday(&(args)->t2, NULL)

#endif /* SIMULATOR */

#if 0
typedef double real_t;
#define ABS fabs
#else
typedef float real_t;
#define ABS fabsf
#endif

/* ------------------------------------------------------------------ */
/* CLI / dispatch                                                     */
/* ------------------------------------------------------------------ */
#define MAX_LOOP_SELECTION 64

typedef struct {
    const char  *loop_names[MAX_LOOP_SELECTION];
    int          loop_count;
    unsigned int tag_mask;
    int          list_only;
    char         init_mode; // wcwang: 'd' for default, 'r' for random seed, 'c' for custom seed
    unsigned int init_seed; // wcwang: seed for random initialization
} run_params_t;

extern run_params_t params;

//run_params_t parse_args(int argc, char **argv);
void parse_args(int argc, char **argv);

#define LINEAR_DEPENDENCE      (1 << 0)
#define INDUCTION_VARIABLE     (1 << 1)
#define GLOBAL_DATA_FLOW       (1 << 2)
#define CONTROL_FLOW           (1 << 3)
#define SYMBOLICS              (1 << 4)
#define STATEMENT_REORDERING   (1 << 5)
#define LOOP_RESTRUCTURING     (1 << 6)
#define NODE_SPLITTING         (1 << 7)
#define EXPANSION              (1 << 8)
#define CROSSING_THRESHOLDS    (1 << 9)
#define REDUCTIONS             (1 << 10)
#define RECURRENCES            (1 << 11)
#define SEARCHING              (1 << 12)
#define PACKING                (1 << 13)
#define LOOP_REROLLING         (1 << 14)
#define EQUIVALENCING          (1 << 15)
#define INDIRECT_ADDRESSING    (1 << 16)
#define CONTROL_LOOPS          (1 << 17)
#define TUNED                  (1 << 18)

// wcwang: macros for initialization modes
#define INIT_DEFAULT 'd'
#define INIT_RANDOM 'r'
#define INIT_CUSTOM 'c'

int is_selected(const char *name, unsigned int tags, const run_params_t *p);


int dummy(real_t[LEN_1D], real_t[LEN_1D], real_t[LEN_1D], real_t[LEN_1D], real_t[LEN_1D], real_t[LEN_2D][LEN_2D], real_t[LEN_2D][LEN_2D], real_t[LEN_2D][LEN_2D], real_t);

void init(int** ip, real_t* s1, real_t* s2);

int initialise_arrays(const char* name);
real_t calc_checksum(const char * name);

#include <stdbool.h>
// Flag to enable MaxDV printing.
extern bool print_MaxDV;
// Variables to store the maximum difference value.
extern real_t MaxDV;
extern int MaxDV_index; // Index to identify the position of MaxDV in the array
extern int MaxDV_arr_index; // Index to identify which array has the MaxDV
extern real_t MaxDV_ratio;
extern int MaxDV_ratio_index; // Index to identify the position of MaxDV_ratio in the array
extern int MaxDV_ratio_arr_index; // Index to identify which array has the MaxDV_ratio
// Save arrays involved in the (scalar) loop for later calculation of maximum difference value (MaxDV)
void MaxDV_save_arrays(const unsigned int mask);
// Compute the maximum difference value (MaxDV) between the arrays saved by MaxDV_save_arrays and the corresponding arrays in the (tuned) loop
real_t MaxDV_compute_error(const unsigned int mask);
// Compute the maximum difference ratio between the arrays saved by MaxDV_save_arrays and the corresponding arrays in the (tuned) loop
real_t MaxDV_compute_error_ratio(const unsigned int mask);
#endif
