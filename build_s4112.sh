#!/bin/sh
# build_s4112.sh -- build the s4112 software-prefetch experiment variants.
#
# Native RISC-V build by default (uses "gcc"). On a cross host, or to use a
# differently-named compiler, set CC:  CC=riscv64-linux-gnu-gcc ./build_s4112.sh
#
# Optional: pick the ip[] index pattern (default = random permutation):
#   INIT=nearseq ./build_s4112.sh   # upstream near-sequential (cache-friendly)
#   INIT=strided ./build_s4112.sh   # coprime-stride permutation
#   INIT=random  ./build_s4112.sh   # random permutation (default)
#
# Produces three binaries in the current directory:
#   s4112_scalar   scalar reference          run: ./s4112_scalar s4112
#   s4112_m1       RVV LMUL=1 gather          run: ./s4112_m1 s4112_ref
#   s4112_m1pf     RVV LMUL=1 gather + prefetch.r (default kernel)
#                                             run: ./s4112_m1pf s4112_ref
#
# All three print one line per loop with wall-clock seconds and a checksum;
# the checksum is identical across variants of the same INIT (correctness
# witness). Assumes VLEN=256 (the hand-unrolled prefetch is tuned for it).
set -e

CC="${CC:-gcc}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/src"

case "${INIT:-random}" in
  nearseq) IDEF="-DINIT_NEARSEQ" ;;
  strided) IDEF="-DINIT_STRIDED" ;;
  random)  IDEF="" ;;
  *) echo "INIT must be nearseq|strided|random" >&2; exit 2 ;;
esac

# ITERS: inner repeat count (kernel runs ITERS times); raise for longer runs.
ITERS="${ITERS:-10000}"

FLAGS="-O3 -march=rv64gcv -DTSVC_ITERATIONS=$ITERS $IDEF -I$SRC"
SRCS="$SRC/common.c $SRC/dummy.c $SRC/tsvc_ref.c $SRC/tsvc.c"
NOVEC="-fno-tree-loop-vectorize -fno-tree-slp-vectorize"

echo "CC=$CC  INIT=${INIT:-random}  ITERS=$ITERS"

# scalar baseline: keep the C s4112 loop scalar (the intrinsic s4112_ref is
# unaffected by -fno-tree-vectorize, but we run the C s4112 from this one)
$CC $FLAGS $NOVEC        $SRCS -lm -o s4112_scalar
# RVV LMUL=1 gather, prefetch elided
$CC $FLAGS -DNO_PREFETCH $SRCS -lm -o s4112_m1
# RVV LMUL=1 gather + prefetch.r (the default kernel)
$CC $FLAGS               $SRCS -lm -o s4112_m1pf

echo "built: s4112_scalar  s4112_m1  s4112_m1pf"
