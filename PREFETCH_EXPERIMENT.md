# s4112 software-prefetch experiment (`prefetching` branch)

This branch modifies the TSVC `s4112` sparse-saxpy reference
(`a[i] += b[ip[i]] * s`, an indirect gather of `b` through the index
array `ip[]`) to study software prefetching of the gather targets on
RISC-V vector hardware (validated on a SpacemiT X60 / BPI-F3, VLEN=256).

The intrinsic kernel lives in `src/tsvc_ref.c` (`s4112_ref`); the `ip[]`
initialization is in `src/common.c` (`init()`).

## What you need

Any RISC-V GNU toolchain whose gcc targets `rv64gcv`. Point `RVV_TOOLCHAIN`
at its root and (for a Linux board) override `CC` with the linux-gnu gcc and
`-static`. The kernel assumes **VLEN=256** (e32m1 → vl=8, e32m8 → vl=64); it
still runs at other VLENs but the hand-unrolled prefetch is tuned for 256.

## Build (one script)

On a **native RISC-V** host whose compiler is just `gcc`:

```sh
./build_s4112.sh
```

This produces three binaries in the current directory — `s4112_scalar`,
`s4112_m1`, `s4112_m1pf` — and prints how to run each. Knobs (environment
variables):

```sh
CC=riscv64-linux-gnu-gcc ./build_s4112.sh   # cross host / other compiler name
INIT=nearseq ./build_s4112.sh               # index pattern: nearseq|strided|random
ITERS=20000  ./build_s4112.sh               # inner repeat count (default 10000)
```

Run them (loop name is the arg; `s4112_ref` is the intrinsic kernel, `s4112`
the scalar C loop):

```sh
./s4112_scalar s4112       # scalar baseline
./s4112_m1     s4112_ref   # RVV LMUL=1 gather, no prefetch
./s4112_m1pf   s4112_ref   # RVV LMUL=1 gather + prefetch.r
```

## Build (via the TSVC Makefile, e.g. cross-compiling)

The reference `s4112_ref` is the vector build (`tsvc_vec`); the scalar
control is `tsvc_novec`. Both come out of `bin/GNU_rvv/`.

```sh
# from the repo root; TC = your toolchain root
TC=$HOME/rvv/riscv
CC="$TC/bin/riscv64-unknown-linux-gnu-gcc -static"
MK="make -C src COMPILER=GNU_rvv SIMULATOR=0 RVV_TOOLCHAIN=$TC CC=\"$CC\""
FLAGS="-O3 -march=rv64gcv -DTSVC_ITERATIONS=10000"

# the winning kernel: RVV LMUL=1 gather + Zicbop prefetch.r (default)
eval $MK flags=\"$FLAGS\"                 && cp bin/GNU_rvv/tsvc_vec  s4112_m1pf
# same kernel, prefetch elided -> plain m1 gather
eval $MK flags=\"$FLAGS -DNO_PREFETCH\"   && cp bin/GNU_rvv/tsvc_vec  s4112_m1
# scalar reference
eval $MK flags=\"$FLAGS\"                 && cp bin/GNU_rvv/tsvc_novec s4112_scalar
```

Force a clean object rebuild between `-D` changes (the flags don't change
source mtimes):
`rm -f src/common.o src/tsvc_ref.o src/tsvc_vec.o src/tsvc_novec.o`.

## Index-pattern switch (reproduces the init study)

`init()` picks the `ip[]` pattern at compile time; the pattern decides whether
prefetch helps at all:

| flag | scheme | effect |
|---|---|---|
| (none) | random permutation (default) | HW-prefetcher-proof — prefetch **wins** |
| `-DINIT_STRIDED` | coprime-stride permutation | HW stride-prefetcher follows it — prefetch loses |
| `-DINIT_NEARSEQ` | upstream near-sequential | spatially local / cache-friendly — prefetch loses |

Add the flag to `FLAGS` above and rebuild all three variants to reproduce the
per-init comparison.

## Run

Binaries take TSVC loop names as args; pass `s4112_ref` (vector) or `s4112`
(scalar). Each prints one line per loop with wall-clock seconds and a
checksum (identical across variants of the same init — the correctness
witness):

```sh
./s4112_m1pf  s4112_ref     # RVV m1 + prefetch
./s4112_m1    s4112_ref     # RVV m1, no prefetch
./s4112_scalar s4112        # scalar
```

Board tips (SpacemiT X60): pin a core (`taskset -c 0`), interleave variants
and allow ~cool-down between runs (passive cooling throttles ~10-20% on long
sequential runs), and use a pty for line-buffered output from the static
binary (`script -qec "./s4112_m1pf s4112_ref" /dev/null`).

## Result on the X60 (random init, median of 3, LEN_1D=32000, 10k iters)

| variant | time | vs scalar |
|---|---|---|
| scalar | 7.41 s | 1.00x |
| RVV gather LMUL=1 | 6.47 s | 1.15x |
| RVV gather LMUL=1 + prefetch.r | 4.84 s | 1.53x |

Under `-DINIT_NEARSEQ` or `-DINIT_STRIDED` the prefetch variant is instead
*slower* than the plain gather — software prefetch pays only when the index
pattern defeats the hardware prefetcher.
