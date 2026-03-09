#!/usr/bin/env python3
"""
Check which loops the compiler auto-vectorizes across variants.

Compares novec vs vec scalar instruction counts to determine if the
auto-vectorizer kicked in. Tuned loops are excluded — this script
is about compiler behavior on scalar code, not hand-written intrinsics.

Designed to compare multiple compiler/toolchain directories in the future
(e.g. bin/clang_rvv vs bin/GNU_rvv).

Requires:
    RVV_TOOLCHAIN=/path/to/riscv

Usage:
    ./tools/check_autovec.py bin/clang_rvv
    ./tools/check_autovec.py bin/clang_rvv bin/GNU_rvv
    ./tools/check_autovec.py bin/clang_rvv --tag=linear_dependence
    ./tools/check_autovec.py bin/clang_rvv -o autovec.csv
"""

import sys
import os
import subprocess
import argparse
import csv

sys.path.insert(0, os.path.dirname(__file__))
from parse_bench import parse, add_speedup

SPIKE_ISA = "rv64gcv_zicntr_zvl128b"
MODES     = ['default', 'precise', 'relaxed']

# auto-vec status per mode, then collapsed to one label
#   yes          — vectorized in all available modes
#   relaxed only — only with -ffast-math
#   anomaly      — unexpected pattern
#   no           — not vectorized in any mode


def get_toolchain():
    tc = os.environ.get('RVV_TOOLCHAIN')
    if not tc:
        print('Error: RVV_TOOLCHAIN is not set.', file=sys.stderr)
        print('  export RVV_TOOLCHAIN=/path/to/riscv', file=sys.stderr)
        sys.exit(1)
    return tc


def run_spike(spike, pk, binary, extra_args):
    cmd = [spike, f'--isa={SPIKE_ISA}', pk, binary] + extra_args
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f'Error running {binary}:', file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        return {}
    records = parse(result.stdout.splitlines(keepends=True))
    return {r['loop']: r['time'] for r in records}


def collect_dir(bin_dir, extra_args, spike, pk):
    """Run all novec/vec variants in a directory, return {mode: {loop: (novec_t, vec_t)}}."""
    times = {}  # mode -> variant -> {loop: time}
    for mode in MODES:
        for kind in ('novec', 'vec'):
            variant = f'tsvc_{kind}_{mode}'
            binary  = os.path.join(bin_dir, variant)
            if not os.path.exists(binary):
                continue
            print(f'  running {os.path.basename(bin_dir)}/{variant}...', file=sys.stderr)
            times.setdefault(mode, {})[kind] = run_spike(spike, pk, binary, extra_args)
    return times


def auto_vec_status(loop, times):
    """
    Collapse per-mode novec/vec comparison into a single label.
    Ignores tuned loops.
    """
    vec_in = {}
    for mode, kinds in times.items():
        novec_t = kinds.get('novec', {}).get(loop)
        vec_t   = kinds.get('vec',   {}).get(loop)
        if novec_t and vec_t and vec_t > 0:
            vec_in[mode] = (novec_t / vec_t) > 1.2

    if not vec_in:
        return 'N/A'
    if all(vec_in.values()):
        return 'yes'
    if not any(vec_in.values()):
        return 'no'
    if vec_in.get('relaxed') and not vec_in.get('default') and not vec_in.get('precise'):
        return 'relaxed only'
    return 'anomaly'


def make_note(statuses, dir_labels):
    """
    Summarize cross-compiler differences.
    Only meaningful when more than one compiler is present.
    """
    if len(statuses) < 2:
        return ''

    unique = set(statuses) - {'N/A'}
    if len(unique) <= 1:
        return 'needs -ffast-math' if unique == {'relaxed only'} else ''

    notes = []
    for i, (label, status) in enumerate(zip(dir_labels, statuses)):
        others = [s for j, s in enumerate(statuses) if j != i and s != 'N/A']
        if status == 'yes' and all(s == 'no' for s in others):
            notes.append(f'{label} only')
        elif status == 'relaxed only' and any(s == 'yes' for s in others):
            notes.append(f'{label} needs -ffast-math')
    if not notes:
        notes.append('differs')
    return ' | '.join(notes)


def get_all_loops(times):
    """Collect all non-tuned loop names."""
    loops = []
    seen  = set()
    for kinds in times.values():
        for loop_times in kinds.values():
            for loop in loop_times:
                if not loop.endswith('_tuned') and loop not in seen:
                    loops.append(loop)
                    seen.add(loop)
    return loops


def main():
    parser = argparse.ArgumentParser(
        description='Check auto-vectorization across compiler variants',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('bin_dirs', nargs='+',
                        help='one or more bin directories, e.g. bin/clang_rvv bin/GNU_rvv')
    parser.add_argument('-o', '--output', default=None,
                        help='save results to CSV file')
    args, extra = parser.parse_known_args()

    toolchain = get_toolchain()
    spike = os.path.join(toolchain, 'bin', 'spike')
    pk    = os.path.join(toolchain, 'riscv64-unknown-elf', 'bin', 'pk')

    # {bin_dir: {mode: {kind: {loop: time}}}}
    all_dir_times = {}
    for bin_dir in args.bin_dirs:
        if not os.path.isdir(bin_dir):
            print(f'  skipping {bin_dir} (not a directory)', file=sys.stderr)
            continue
        all_dir_times[bin_dir] = collect_dir(bin_dir, extra, spike, pk)

    if not all_dir_times:
        print('No valid bin directories found.', file=sys.stderr)
        sys.exit(1)

    # collect all loop names across all dirs
    all_loops = []
    seen = set()
    for times in all_dir_times.values():
        for loop in get_all_loops(times):
            if loop not in seen:
                all_loops.append(loop)
                seen.add(loop)

    dir_labels = [os.path.basename(d.rstrip('/')) for d in all_dir_times]

    # warn if loop sets differ across compilers
    loop_sets = {
        os.path.basename(d.rstrip('/')): set(get_all_loops(t))
        for d, t in all_dir_times.items()
    }
    if len(loop_sets) > 1:
        all_seen = set.union(*loop_sets.values())
        for label, loops in loop_sets.items():
            missing = all_seen - loops
            if missing:
                print(f'  warning: {label} missing {len(missing)} loop(s): '
                      + ', '.join(sorted(missing)), file=sys.stderr)

    if args.output:
        with open(args.output, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['loop'] + dir_labels + ['notes'])
            writer.writeheader()
            for loop in all_loops:
                statuses = [auto_vec_status(loop, all_dir_times[d]) for d in all_dir_times]
                row = {'loop': loop, 'notes': make_note(statuses, dir_labels)}
                for label, status in zip(dir_labels, statuses):
                    row[label] = status
                writer.writerow(row)
        print(f'Written to {args.output}')
    else:
        col = 16
        header = f"\n{'loop':<20}" + ''.join(f"{l:>{col}}" for l in dir_labels) + f"  notes"
        print(header)
        print('-' * (20 + col * len(dir_labels) + 20))
        for loop in all_loops:
            statuses = [auto_vec_status(loop, all_dir_times[d]) for d in all_dir_times]
            note = make_note(statuses, dir_labels)
            row = f"  {loop:<18}"
            for status in statuses:
                row += f"{status:>{col}}"
            if note:
                row += f"  {note}"
            print(row)


if __name__ == '__main__':
    main()