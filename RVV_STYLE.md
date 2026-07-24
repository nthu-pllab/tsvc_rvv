# RVV intrinsic coding convention (`src/tsvc_ref.c`)

Scope: the `#ifndef STAGED` **intrinsic reference branches only**. The staged scalar sources are the
benchmark itself — they stay faithful to original TSVC style and are NEVER restyled. Guiding rule:
**readability over hacky optimization** — the reference demonstrates a legal, structure-faithful
vectorization strategy (see `paper/results/docs/methodology.md`); it is teaching material first,
a performance ceiling second.

## 1. Canonical strip-mining idiom

**Form A (default — index-based).** Use for every unit-stride and constant-stride loop. The index `i`
matches the scalar loop's index, so reference and staged source read in parallel:

```c
size_t n = LEN_1D;
size_t vl;
for (size_t i = 0; i < n; i += vl) {
    vl = __riscv_vsetvl_e32m8(n - i);
    vfloat32m8_t vb = __riscv_vle32_v_f32m8(&b[i], vl);
    vfloat32m8_t va = __riscv_vfadd_vf_f32m8(vb, 1.0f, vl);
    __riscv_vse32_v_f32m8(&a[i], va, vl);
}
```

- `vsetvl` is the first statement of the body; its argument is always the remaining count (`n - i`).
- Strided access stays index-based: `__riscv_vlse32_v_f32m8(&a[2*i + 1], stride, vl)`.
- Loops not starting at 0 keep the natural offset: `for (size_t i = 1; i < n; i += vl)`.
- **Descending variant** (loops that must run high-to-low, e.g. the s112 WAR reversal):
  `for (size_t i = n; i > 0; i -= vl) { vl = __riscv_vsetvl_e32m8(i); size_t base = i - vl; ... }`
  — the strip covers `[base, base + vl)`. A reversed loop with NO dependence is just a forward map:
  use plain Form A ascending (s1112).

**Form D (reduction).** Wide accumulator initialized at `vlmax`, partial per-strip adds, ONE final
`vfredusum`/`vfredmax` after the loop:

```c
size_t vlmax = __riscv_vsetvlmax_e32m8();
vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
for (size_t i = 0; i < n; i += vl) {
    vl = __riscv_vsetvl_e32m8(n - i);
    vfloat32m8_t va = __riscv_vle32_v_f32m8(&a[i], vl);
    vsum = __riscv_vfadd_vv_f32m8_tu(vsum, vsum, va, vl);
}
vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum, __riscv_vfmv_v_f_f32m1(0.0f, 1), vlmax);
```

Accumulator updates on partial strips MUST use the `_tu` (tail-undisturbed) intrinsic: the plain
tail-agnostic form may legally clobber accumulator lanes >= vl on the tail strip (latent even when
current sizes divide vlmax exactly). Masked accumulator updates (conditional reductions, s3111)
MUST use `_tumu` with the accumulator as merge destination — the `_m` form's masked-off result
lanes are agnostic per spec and only survive by accident of register allocation. The per-strip `vfredusum`-into-m1 variant (s118) is also
acceptable when the reduction is per-outer-iteration.

**There is no pointer-walk form.** Every kernel — including diagonal/wavefront walks — expresses its
addresses by index (s2111: element `k` of anti-diagonal `d` is `aa[j_lo+k][d-(j_lo+k)]`, a constant
stride). If a future kernel genuinely cannot, raise it for discussion rather than silently deviating.

**Form C (carry loop).** Scans and recurrences carrying a scalar across strips use Form A plus a
named carry initialized before the loop and updated at the strip bottom (`real_t carry = a[0];` …
`carry = __riscv_vfmv_f_s_...;`). Prefer the name `carry` (or `prev0/prev1` for second-order).

Banned: assigning `vl` inside the body but consuming it in a `for`-update comma list that also bumps
several pointers (`for (size_t vl; n > 0; n -= vl, p += vl, q += vl, ...)`) — correct but subtle;
`while`-loops mixing `avl` countdown and index stepping in the same file. One idiom, everywhere.

## 2. Naming

| thing | name | notes |
|---|---|---|
| vector length | `size_t vl` | always; never reused across nested strip loops |
| trip count | `n` (`size_t`) | |
| vector of array X's values | `vX` (`va`, `vb`, `vaa`) | the dominant existing style; never `avec`/`bvec` |
| derived vector | `v<semantic>` | `vsum`, `vmax`, `vabs_a`, `vres` (result to be stored) |
| broadcast constants | `vzero`, `vone` | |
| single mask | `mask` | |
| multiple masks | `m_<condition>` | `m_pos`, `m_found`, `m_before_stop` |
| index vector | `vidx` | `vid` reserved for the raw `__riscv_vid_v_*` result |
| scalar carry | `carry` / `prev0`,`prev1` | Form C |
| reduction scalar | semantic | `sum`, `maxval`, `first` (from `vfirst`) |
| byte stride | `stride` / `stride_<x>` | `const ptrdiff_t`, computed from `sizeof(real_t)` |

No shorthand macros over intrinsics (`#define VSETVL ...`): full `__riscv_*` names keep every loop
self-contained and greppable. No typedefs that hide LMUL.

## 3. Types

- **The intrinsic reference is f32/e32-only by design** — every kernel uses `vfloat32*` types and
  `e32` `vsetvl`; `real_t` is `float` (the `double` path in `common.h` is dead code). Raw `float`
  in intrinsic branches is therefore *not* a portability defect. The constraint is stated once and
  enforced at the top of `tsvc_ref.c`:
  `_Static_assert(sizeof(real_t) == sizeof(float), "intrinsic reference is RVV e32/f32-only");`
- Within that constraint, prefer `real_t` in declarations/`sizeof` for uniform reading with the
  staged scalar branch — but this is low-priority polish. What is NOT acceptable is mixing both in
  one function (e.g. `float *ptr_a` beside `real_t max` in s318).
- `size_t` for `i`, `n`, `vl`, `avl`, and `__riscv_vcpop_m_*` results.
- `long` for `__riscv_vfirst_m_*` results (its return type); test `>= 0`, cast once when indexing.
- `const ptrdiff_t` for byte strides.
- No silent signed/unsigned mixing: loop bounds compared against `size_t i` are `size_t`.

## 4. LMUL policy

Default **m8** (project rule: max LMUL without hot-loop spilling). Any narrower LMUL gets its
justification recorded in the loop's LVP record (e.g. "m2: 10 live vregs in the log-step kernel"),
not in a source comment. Never per-loop board tuning.

## 5. Benchmark-harness rules

- The `nl` bound is always `BENCH_ITERS(scale, div)` — never raw `iterations` — and **identical**
  between the intrinsic and staged branches of the same function.
- `dummy(...)` is called once per `nl` iteration in every branch.
- Checksum via `calc_checksum("sNNN")` unless the original TSVC function returns a custom value;
  a deviation gets a comment naming the original's return.
- No dead variables in the intrinsic branch (declared-but-unused scalars from the scalar original).

## 6. Comments: none inside the intrinsic branch

**The intrinsic implementation carries NO comments at all.** The code must be self-explanatory
through the naming and idiom rules above. During migration, every existing comment inside an
`#ifndef STAGED` branch (strategy notes, per-line narration, parity-trick explanations like
s2111's reciprocal-multiply, `[TSVC RVV]` blocks that sit inside the branch) is deleted.

Where the information goes instead:
- idiom / strategy / LMUL rationale → the loop's LVP record (`lvp_sweep.json`: `challenge`,
  `oracle`, `idiom`) and `paper/results/docs/`;
- measurement-parity tricks and reference-policy triage notes → the LVP record `note` field.

Unchanged: the `/* intrinsic reference */` and `/* staged scalar source */` markers on the
preprocessor guards and the `/* stage n: label */` guard contract (checker-parsed), and the
original TSVC description comment at function top — those sit outside the intrinsic branch.

## 7. Formatting

4-space indent; `while (cond) {` / `for (...) {` with spaces; one intrinsic call per statement line;
spaces around `=` and after commas; no trailing whitespace; no tabs. Vertical alignment only where it
exposes symmetry (slide pairs in scan kernels). Blank line between load block / compute block / store
block in longer kernels.

## 8. What stays out

Per the structure-faithful reference policy: no unroll-and-jam, no interleaving, no per-target
tuning, no init-pattern exploitation, no micro-guards without semantic need (a `vse` with `vl==0`
is already a no-op). The reference vectorizes the loop *as written* — legality-necessary transforms
and the idiom only.

## 9. Enforcement

`check_style.py` (planned, sibling of `check_lvp.py`) lints the mechanical subset: ANY comment
inside an `#ifndef STAGED` intrinsic branch, mixed `float`/`real_t` within one function, raw
`iterations`, trailing whitespace, `while(`/`for(` spacing, banned names (`avec`, `bvec`, `temp`,
`vmask`), non-`size_t vl`, presence of the f32 `_Static_assert`. Keep it at 0 findings, same as
`check_lvp.py`.
