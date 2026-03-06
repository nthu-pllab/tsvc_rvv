#!/usr/bin/env python3
"""
Run TSVC benchmark variants on spike and show aggregated tuned speedup.

Requires:
    RVV_TOOLCHAIN=/path/to/riscv  (e.g. /home/hmlai/rvv/riscv)

Usage:
    ./tools/run_bench.py bin/clang_rvv                        # run all variants
    ./tools/run_bench.py bin/clang_rvv s000 s121              # specific loops
    ./tools/run_bench.py bin/clang_rvv --tag=linear_dependence
    ./tools/run_bench.py bin/clang_rvv -o results.csv
    spike ... | ./tools/run_bench.py -                        # from stdin (single variant)
    ./tools/run_bench.py bench.txt                            # from file (single variant)
"""

import sys
import os
import subprocess
import argparse
import csv

sys.path.insert(0, os.path.dirname(__file__))
from parse_bench import parse, add_speedup

SPIKE_ISA = "rv64gcv_zicntr_zvl128b"
VARIANTS = [
    'tsvc_novec_default',
    'tsvc_novec_precise',
    'tsvc_novec_relaxed',
    'tsvc_vec_default',
    'tsvc_vec_precise',
    'tsvc_vec_relaxed',
]
MODES = ['default', 'precise', 'relaxed']


# ── helpers ───────────────────────────────────────────────────────────────────

def get_toolchain():
    tc = os.environ.get('RVV_TOOLCHAIN')
    if not tc:
        print('Error: RVV_TOOLCHAIN is not set.', file=sys.stderr)
        print('  export RVV_TOOLCHAIN=/path/to/riscv', file=sys.stderr)
        sys.exit(1)
    return tc


def run_spike(spike, pk, binary, extra_args):
    """Run a single binary on spike and return parsed+annotated results."""
    cmd = [spike, f'--isa={SPIKE_ISA}', pk, binary] + extra_args
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f'Error running {binary}:', file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        return []
    return add_speedup(parse(result.stdout.splitlines(keepends=True)))


def read_input(source):
    """Read lines from stdin ('-'), a file, or return None if source is a directory."""
    if source == '-':
        return sys.stdin.readlines()
    if os.path.isfile(source):
        with open(source) as f:
            return f.readlines()
    return None  # directory — use multi-variant mode


# ── analysis ──────────────────────────────────────────────────────────────────

def auto_vec_status(base, all_results, available):
    """
    Summarize whether the compiler auto-vectorized the scalar loop per math mode.
      yes          — vectorized in all available modes
      relaxed only — only vectorized with -ffast-math
      anomaly      — unexpected pattern (e.g. default but not relaxed)
      no           — not vectorized in any mode
    """
    vec_in = {}
    for mode in MODES:
        novec_v = f'tsvc_novec_{mode}'
        vec_v   = f'tsvc_vec_{mode}'
        if novec_v not in available or vec_v not in available:
            continue
        ns = all_results[novec_v].get(base)
        vs = all_results[vec_v].get(base)
        if ns and vs and vs['time'] > 0:
            vec_in[mode] = (ns['time'] / vs['time']) > 1.2

    if not vec_in:
        return 'N/A'
    if all(vec_in.values()):
        return 'yes'
    if not any(vec_in.values()):
        return 'no'
    if vec_in.get('relaxed') and not vec_in.get('default') and not vec_in.get('precise'):
        return 'relaxed only'
    return 'anomaly'


def summarize(loop, base, all_results, available):
    """Return (best_speedup, auto_vec, notes) for a tuned loop across all variants."""
    tuned_times = []
    speedups = []
    for variant in available:
        tr = all_results[variant].get(loop)
        if tr and tr['speedup'] not in ('N/A', ''):
            tuned_times.append(tr['time'])
            speedups.append(float(tr['speedup'].replace('x', '')))

    if not speedups:
        return 'N/A', 'N/A', ''

    best     = f"{max(speedups):.2f}x"
    auto_vec = auto_vec_status(base, all_results, available)

    warnings = []
    if len(set(tuned_times)) > 1:
        mn, mx = min(tuned_times), max(tuned_times)
        warnings.append(f"tuned varies {(mx - mn) / mn * 100:.0f}%")
    if max(speedups) < 2.0:
        warnings.append("low speedup")

    return best, auto_vec, ' | '.join(warnings) if warnings else 'ok'


# ── display ───────────────────────────────────────────────────────────────────

def print_single(results):
    """Pretty-print results from a single variant (stdin or file)."""
    tuned = [r for r in results if r['loop'].endswith('_tuned')]
    if not tuned:
        print('No tuned loops found.')
        return
    scalar_time = {r['loop']: r['time'] for r in results if not r['loop'].endswith('_tuned')}
    print(f"{'loop':<20} {'scalar time':>12} {'tuned time':>12} {'speedup':>10}")
    print('-' * 58)
    for r in tuned:
        base = r['loop'].replace('_tuned', '')
        st   = scalar_time.get(base, 'N/A')
        print(f"  {r['loop']:<18} {str(st):>12} {r['time']:>12} {r['speedup']:>10}")


def print_aggregate(all_results, available, all_loops):
    """Pretty-print aggregated results across all variants."""
    short   = [v.replace('tsvc_', '') for v in available]
    col     = 14
    sum_col = 12
    header  = (f"\n{'loop':<20}"
               + ''.join(f"{s:>{col}}" for s in short)
               + f"{'best':>{sum_col}}"
               + f"{'auto_vec':>{sum_col}}"
               + f"  {'notes'}")
    print(header)
    print('-' * (20 + col * len(available) + sum_col * 3))

    for loop in all_loops:
        base = loop.replace('_tuned', '')
        best, auto_vec, notes = summarize(loop, base, all_results, available)

        row = f"  {base+' (scalar)':<18}"
        for v in available:
            sr = all_results[v].get(base)
            row += f"{sr['time'] if sr else 'N/A':>{col}}"
        print(row)

        row = f"  {loop+' (tuned)':<18}"
        for v in available:
            tr = all_results[v].get(loop)
            row += f"{tr['time'] if tr else 'N/A':>{col}}"
        print(row)

        row = f"  {'speedup':<18}"
        for v in available:
            tr = all_results[v].get(loop)
            row += f"{tr['speedup'] if tr else 'N/A':>{col}}"
        row += f"{best:>{sum_col}}{auto_vec:>{sum_col}}  {notes}"
        print(row)
        print()


def write_csv(path, all_results, available, all_loops):
    with open(path, 'w', newline='') as f:
        fieldnames = ['loop', 'variant', 'scalar_time', 'tuned_time', 'speedup',
                      'best_speedup', 'auto_vec', 'notes']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for loop in all_loops:
            base = loop.replace('_tuned', '')
            best, auto_vec, notes = summarize(loop, base, all_results, available)
            for variant in available:
                tr = all_results[variant].get(loop)
                sr = all_results[variant].get(base)
                writer.writerow({
                    'loop':         loop,
                    'variant':      variant,
                    'scalar_time':  sr['time'] if sr else 'N/A',
                    'tuned_time':   tr['time'] if tr else 'N/A',
                    'speedup':      tr['speedup'] if tr else 'N/A',
                    'best_speedup': best,
                    'auto_vec':     auto_vec,
                    'notes':        notes,
                })
    print(f'Written to {path}')


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Run TSVC benchmarks on spike and report tuned speedup',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('source',
                        help='bin dir (e.g. bin/clang_rvv), a result file, or - for stdin')
    parser.add_argument('loops', nargs='*',
                        help='optional loop names or flags passed to the binary')
    parser.add_argument('-o', '--output', default=None,
                        help='save results to CSV file')
    args, extra = parser.parse_known_args()
    args.loops = args.loops + extra

    # ── single-variant mode (stdin or file) ───────────────────────────────────
    lines = read_input(args.source)
    if lines is not None:
        results = add_speedup(parse(lines))
        if not results:
            print('No benchmark results found.', file=sys.stderr)
            sys.exit(1)
        if args.output:
            with open(args.output, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['loop', 'time', 'checksum', 'speedup'])
                writer.writeheader()
                writer.writerows(results)
            print(f'Written {len(results)} rows to {args.output}')
        else:
            print_single(results)
        return

    # ── multi-variant mode (bin directory) ────────────────────────────────────
    toolchain = get_toolchain()
    spike = os.path.join(toolchain, 'bin', 'spike')
    pk    = os.path.join(toolchain, 'riscv64-unknown-elf', 'bin', 'pk')

    all_results = {}
    available   = []
    for variant in VARIANTS:
        binary = os.path.join(args.source, variant)
        if not os.path.exists(binary):
            print(f'  skipping {variant} (not found)', file=sys.stderr)
            continue
        print(f'  running {variant}...', file=sys.stderr)
        results = run_spike(spike, pk, binary, args.loops)
        all_results[variant] = {r['loop']: r for r in results}
        available.append(variant)

    if not available:
        print('No variants found.', file=sys.stderr)
        sys.exit(1)

    all_loops = []
    seen = set()
    for variant in available:
        for loop in all_results[variant]:
            if loop.endswith('_tuned') and loop not in seen:
                all_loops.append(loop)
                seen.add(loop)

    if not all_loops:
        print('No tuned loops found.', file=sys.stderr)
        sys.exit(1)

    if args.output:
        write_csv(args.output, all_results, available, all_loops)
    else:
        print_aggregate(all_results, available, all_loops)


if __name__ == '__main__':
    main()