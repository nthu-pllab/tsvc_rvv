#ifndef TSVC_ARRAY_HDR
#define TSVC_ARRAY_HDR

// Arrays used by TSVC and common.c

#define ARRAY_ALIGNMENT 64

extern __attribute__((aligned(ARRAY_ALIGNMENT))) real_t flat_2d_array[LEN_2D*LEN_2D];

extern __attribute__((aligned(ARRAY_ALIGNMENT))) real_t x[LEN_1D];

extern __attribute__((aligned(ARRAY_ALIGNMENT))) real_t a[LEN_1D],b[LEN_1D],c[LEN_1D],d[LEN_1D],e[LEN_1D],
                                   aa[LEN_2D][LEN_2D],bb[LEN_2D][LEN_2D],cc[LEN_2D][LEN_2D],tt[LEN_2D][LEN_2D];

extern __attribute__((aligned(ARRAY_ALIGNMENT))) int indx[LEN_1D];

extern real_t* __restrict__ xx;
extern real_t* yy;

// Bitmasks of arrays to save for MaxDV
#define ARRAY_FLAT_2D_ARRAY  (1 << 0)
#define ARRAY_X  (1 << 1)
#define ARRAY_A  (1 << 2)
#define ARRAY_B  (1 << 3)
#define ARRAY_C  (1 << 4)
#define ARRAY_D  (1 << 5)
#define ARRAY_E  (1 << 6)
#define ARRAY_AA (1 << 7)
#define ARRAY_BB (1 << 8)
#define ARRAY_CC (1 << 9)
#define ARRAY_TT (1 << 10)
#define ARRAY_INDX (1 << 11)
#define ARRAY_XX (1 << 12)
#define ARRAY_YY (1 << 13)

#define NUM_ARRAYS 14
extern char* array_names[]; // Array names for printing

typedef enum {FLAT_2D_ARRAY_NameIDX, X_NameIDX, A_NameIDX, B_NameIDX, C_NameIDX, D_NameIDX, E_NameIDX,
              AA_NameIDX, BB_NameIDX, CC_NameIDX, TT_NameIDX, INDX_NameIDX, XX_NameIDX, YY_NameIDX} array_name_index_t;

// initial array values for random init_mode
extern real_t flat_2d_array_init[LEN_2D*LEN_2D];
extern real_t x_init[LEN_1D];
extern real_t a_init[LEN_1D],b_init[LEN_1D],c_init[LEN_1D],d_init[LEN_1D],e_init[LEN_1D],
       aa_init[LEN_2D][LEN_2D],bb_init[LEN_2D][LEN_2D],cc_init[LEN_2D][LEN_2D],tt_init[LEN_2D][LEN_2D];

#endif
