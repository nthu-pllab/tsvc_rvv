# Loop Provenance and Naming

Per-loop lineage for the 151 loops in this release. The suite descends from:

1. **1988** — Callahan, Dongarra, Levine, *Vectorizing Compilers: A Test Suite and Results*
   (Supercomputing '88): 100 Fortran loops. Names encode `s` + area + subcategory + test
   (e.g. `s2101` = area 2 vectorization, subcategory 10 diagonals, test 1).
2. **1991** — Levine, Callahan, Dongarra (*Parallel Computing* 17): expanded Fortran suite,
   122 test loops + 13 control loops (`v`-prefixed). This is the provenance baseline below.
3. **2011** — Maleki et al. (PACT): C translation (f2c + manual adjustment), **+23 loops
   added, −7 goto-based loops removed** → 151. Neither list is documented in the paper;
   the additions and the naming scheme below are reconstructed from the released code.
4. **TSVC_2** — modernized C99 harness (checksums, timing); base of this release.

## The extension naming scheme (reconstructed)

The 2011 additions reuse the positional name space with a **variant-prefix scheme**: a
digit `k` prepended after `s` marks the k-th variant of the parent loop.

    s1112 = variant 1 of s112     s1244 = variant 1 of s244
    s2244 = variant 2 of s244     s1251/s2251/s3251 = variants 1/2/3 of s251

This collides with the original positional encoding (a 4-digit name can also mean
"subcategory >= 10": `s2101` is original area 2.10.1, not a variant). The two schemes are
distinguishable only via this table.

## 2011 additions (22 found in the code; the paper claims 23 — see Discrepancies)

| loop | parent (scheme) | note |
|---|---|---|
| s000 | — | baseline/timing kernel, no Fortran ancestor |
| s1111 | s111 | |
| s1112 | s112 | |
| s1113 | s113 | |
| s1115 | s115 | |
| s1119 | s119 | |
| s1161 | s161 | |
| s1213 | s213 (!) | **s213 does not exist in the suite** — parent removed or never ported |
| s1221 | s221 | |
| s1232 | s232 | |
| s1244 | s244 | |
| s1251 | s251 | |
| s1279 | s279 | |
| s1281 | s281 | |
| s1351 | s351 | |
| s1421 | s421 | |
| s2233 | s233 | variant 2 (s1233 absent) |
| s2244 | s244 | variant 2 |
| s2251 | s251 | variant 2 |
| s2275 | s275 | variant 2 (s1275 absent) |
| s3251 | s251 | variant 3 |
| s31111 | ambiguous | scheme reads "variant 3 of s1111"; semantics (32-element sum) is s3111-family |

All remaining 128 `s`-loops and the `v`-prefixed control loops carry provenance
`original-fortran-v3.0(1991)`.

## Removed in 2011 (7 loops)

"(obsolete) loops that are formed with gotos and conditions" (Maleki et al., §II.1) —
the identities are not listed in the paper. Reconstructing them requires the 1991 Fortran
listing (ANL MCS-TM-109); **pending**. The holes they left in the numbering are silent.

## Discrepancies (open)

- Paper says 23 additions; code-level provenance finds 22. Either one addition is
  misattributed here, or the paper's count includes a removed-and-replaced loop.
- s1213's parent s213 is absent from all C versions we examined.
- s31111's parent is ambiguous between the two schemes (see table).

This table is the authoritative naming reference for the release; source-code comments
and paper tables defer to it.
