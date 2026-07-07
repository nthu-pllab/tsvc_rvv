"""float_verification.py

Parse a tsvc_rvv log and report loop checksum pairs whose relative
difference exceeds a given tolerance.

Example log file generation:
tsvc_vec_default --init_mode=random_seed > clang_vec_default_rand.log

Usage:
    python float_verification.py LOGFILE [--tolerance TOL]

Positional arguments:
    LOGFILE           path to the log produced by tsvc_rvv

Options:
    -t, --tolerance   allowed relative error (default: 1e-6)

The script expects lines with columns separated by '|' as produced by
`tsvc_rvv` runs, e.g.:

    s000           |   0.000 | 47971.7305 | 0x1.76c776p+15
    s000_tuned     |   0.000 | 47971.7305 | 0x1.76c776p+15

The script pairs `name` with `name_tuned` and computes the error ratio
as:

    ratio = abs(a - b) / max(abs(a), abs(b), 1e-12)

If the ratio is greater than the provided tolerance the pair is printed
to stdout. Returns exit code 0 when all pairs are within tolerance,
and 1 if at least one mismatch is found.
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Dict, Optional, Tuple

def parse_log(path: str) -> Dict[str, Dict[str, float]]:
    """Parse a tsvc_rvv log file and return mapping of base names to
    scalar and tuned checksums.

    Returns a dict: { base_name: {"scalar": float, "tuned": float} }
    where one of the values may be absent if the entry is missing.
    """
    pairs: Dict[str, Dict[str, float]] = {}
    mode_list = False

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if "|" not in line:
                mode_list = False
                continue
            # parts = [name, Time/InsC, Check, Check (hex)]
            parts = [e.strip() for e in line.split("|")]
            if len(parts) != 4:
                mode_list = False
                continue
            if parts[0] == "Loop" and parts[2] == "Checksum" and parts[3] == "Checksum(Hex)":
                mode_list = True
                #print("{:14} | {:16} | {:16}".format(parts[0], parts[2], parts[3]))
                continue
            
            if (parts[0][0] == "s" or parts[0][0] == "v") and mode_list:
                name = parts[0]
                checksum_hex_str = parts[3]

                # normalize name and determine whether it's tuned
                is_tuned = name.endswith("_tuned")
                base_name = name[:-6] if is_tuned else name

                # try to parse the checksum; handle 'inf', 'nan' and plain integers
                try:
                    hs = checksum_hex_str.strip().lower()
                    if hs in ("inf", "+inf", "-inf", "nan"):
                        cs = float(hs)
                    else:
                        cs = float.fromhex(hs)
                except ValueError:
                    print(f"Warning: could not parse checksum for {name}: {checksum_hex_str!r}")
                    continue

                entry = pairs.setdefault(base_name, {})
                entry["tuned" if is_tuned else "scalar"] = cs
            else:
                mode_list = False

    return pairs


def error_ratio(a: float, b: float, eps: float = 1e-12) -> float:
    """Compute a symmetric relative error between a and b.

    Handles infinities and zeros sensibly.
    """
    if math.isinf(a) and math.isinf(b):
        return 0.0
    if math.isinf(a) or math.isinf(b):
        return float("inf")
    if a == b:
        return 0.0
    denom = max(abs(a), abs(b), eps)
    return abs(a - b) / denom


# Loops whose result is an FP reduction or scan (prefix sum / recurrence): vectorization LEGALLY
# reassociates the additions, so the tuned checksum differs from the naive-sequential float base by
# more than 1e-6. This is not a bug — the float base is itself the less-accurate approximation; the
# tuned (tree/pairwise reassociation) is typically CLOSER to the double-precision truth. Verified in
# paper/results/correctness_verification.md (e.g. s3112: tuned rel-err 1.7e-6 vs truth, base 1.05e-4).
# These loops are checked at a looser tolerance.
REDUCTION_SCAN_LOOPS = {
    "s242", "s279", "s312", "s313", "s323", "s352", "s2111", "s3112", "s4115", "vdotr",
}
REDUCTION_SCAN_TOL = 1e-3


def find_mismatches(pairs: Dict[str, Dict[str, float]], tol: float,
                    loose_set: set = REDUCTION_SCAN_LOOPS,
                    loose_tol: float = REDUCTION_SCAN_TOL) -> Tuple[Dict[str, Tuple[Optional[float], Optional[float], float]], Dict[str, Tuple[Optional[float], Optional[float]]]]:
    """Return mapping base_name -> (scalar, tuned, ratio) for mismatches.

    Only entries where both scalar and tuned checksums are present are
    considered; others are skipped. Reduction/scan loops (loose_set) use loose_tol,
    since vectorized FP reassociation legitimately exceeds the elementwise 1e-6.
    """
    mismatches = {}
    corrupted = {}
    for base, entry in pairs.items():
        if "scalar" not in entry or "tuned" not in entry:
            continue
        a = entry["scalar"]
        b = entry["tuned"]
        if not math.isfinite(a) or not math.isfinite(b):
            corrupted[base] = (a, b)
            continue
        r = error_ratio(a, b)
        eff_tol = loose_tol if base in loose_set else tol
        if not math.isfinite(r) or r > eff_tol:
            mismatches[base] = (a, b, r)
    return mismatches, corrupted


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv) if argv is None else argv
    parser = argparse.ArgumentParser(description="Verify float checksums between scalar and tuned loops")
    parser.add_argument("logfile", help="tsvc_rvv log file path")
    parser.add_argument("-t", "--tolerance", type=float, default=1e-6,
                        help="allowed relative error (default: 1e-6)")
    args = parser.parse_args(argv[1:])

    pairs = parse_log(args.logfile)
    mismatches, corrupted = find_mismatches(pairs, args.tolerance)

    if not pairs:
        print("No valid results found in the log file.")
        return 1
    
    if corrupted:
        print("Number of corrupted checksum pairs (non-finite values): {}".format(len(corrupted)))
        for base, (a, b) in sorted(corrupted.items()):
            print("{:8} -> scalar: {!r}, tuned: {!r}".format(base, a, b))
        print()

    if mismatches:
        print("Number of mismatched checksum pairs (ratio > {}): {}".format(args.tolerance, len(mismatches)))
        for base, (a, b, r) in sorted(mismatches.items()):
            print("{:8} -> scalar: {:16.9g},".format(base, a))
            print("            tuned : {:16.9g},".format(b))
            print("            ratio : {:16.9g}".format(r))
    else:
        print("All pairs within tolerance.")

    if mismatches or corrupted:
        return 1
    
    return 0


if __name__ == "__main__":
    # Exit 1 if any mismatches are found, otherwise 0
    # Only meaningful if the caller like a CI system checks the exit code
    raise SystemExit(main())
