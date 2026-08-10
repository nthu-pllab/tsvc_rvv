# TSVC-RVV

TSVC-RVV is a diagnostic extension of the Test Suite for Vectorizing Compilers (TSVC) for evaluating RISC-V Vector (RVV) auto-vectorization. It accompanies our submission to the International Workshop on RISC-V for HPC (RISCV-HPC) at SC26:

> *TSVC-RVV: A Diagnostic Extension of TSVC for Evaluating RISC-V Auto-Vectorization*

This repository is modified from [UoB-HPC/TSVC_2](https://github.com/UoB-HPC/TSVC_2) and extends all 151 loops with:

- **RVV intrinsic reference implementations** (`sNNN_ref` in `src/tsvc_ref.c`) — one concrete, executable RVV vectorization strategy per loop.
- **Staged transformation references** — cumulative, semantics-preserving scalar C stages for loops that Clang, GCC, or both fail to vectorize, selected with `-DSTAGED -DTRANSFORM_STAGE=k`.

## Differences from TSVC_2 (two loops)

- **s222**: restored the original 1988 Fortran recurrence `b[i] = b[i-1]*b[i-1]*a[i]`. The 2011 C port (inherited by TSVC_2) carries the recurrence in `e[i] = e[i-1]*e[i-1]`, disconnecting it from the updates to `a` and changing the tested dependence pattern.
- **s13110**: kept as a distinct 2D max-only reduction (no index tracking). TSVC_2 added `xindex`/`yindex` updates, which makes its s13110 identical to s3110.

See the paper's Motivation section for the full rationale.

## Building

Requirements: an RVV-capable Clang (tested 21.1.1) and/or RISC-V GNU toolchain (`riscv64-unknown-elf`, tested GCC 15.1.0); [Spike](https://github.com/riscv-software-src/riscv-isa-sim) + `pk` for simulation. Set:

- `RVV_CLANG` — path to the clang binary
- `RVV_TOOLCHAIN` — RISC-V GNU toolchain root (sysroot + linker; also provides GCC builds)

The makefiles stop with an explanatory error if these are missing.

```sh
# Clang, simulator build (instret measurement, reduced CHECK_FAST sizes)
make -C src COMPILER=clang_rvv FAST_MATH=1 \
     RVV_CLANG=/path/to/clang RVV_TOOLCHAIN=/path/to/riscv \
     EXTRA_FLAGS="-DCHECK_FAST -DPREFAULT" SUFFIX=_default

# GCC equivalent
make -C src COMPILER=GNU_rvv FAST_MATH=1 \
     RVV_TOOLCHAIN=/path/to/riscv \
     EXTRA_FLAGS="-DCHECK_FAST -DPREFAULT" SUFFIX=_default

# Run on Spike (VLEN via zvl128b/zvl256b/zvl512b)
spike --isa=rv64gcv_zicntr_zvl128b pk bin/clang_rvv/tsvc_vec_default s000 s000_ref
```

Build knobs (combine as needed):

| Knob | Effect |
|---|---|
| `FAST_MATH=1` | `-ffast-math` (the paper's evaluated configuration) |
| `VEC_BYPASS=1` | bypassed cost model (capability control) |
| `SIMULATOR=0` | wall-clock timing (`gettimeofday`) for real boards; default measures `instret` |
| `EXTRA_FLAGS="-DSTAGED -DTRANSFORM_STAGE=k"` | select staged scalar sources, stage `k` (loops without stage `k` stay at their deepest stage) |
| `EXTRA_FLAGS="-DTSVC_ITERATIONS=1000"` | full array sizes with 1000 repetitions (board runs) |
| `EXTRA_FLAGS="-DCHECK_FAST -DPREFAULT"` | reduced sizes for cheap simulation; pre-fault code pages so demand paging never lands in the measured `instret` bracket |

Each build produces `tsvc_vec<SUFFIX>` (auto-vectorization enabled) and `tsvc_novec<SUFFIX>` (scalar baseline: `-fno-vectorize -fno-slp-vectorize` / `-fno-tree-loop-vectorize -fno-tree-slp-vectorize`). Every loop `sNNN` is followed by its intrinsic reference `sNNN_ref`; checksums must match (reductions within relative error 1e-6 under fast-math, see `float_verification.py`).

For real RVV Linux boards, build a static binary with `SIMULATOR=0` and `-DTSVC_ITERATIONS=1000`; the bare-metal newlib binaries also run directly on Linux (syscall-compatible), or use `COMPILER=clang_rvv_linux` for a glibc target.

## License

See `license.txt` (inherited from TSVC_2).
