#!/usr/bin/env python3
"""
Parse TSVC benchmark output.

Usage:
    spike ... | ./parse_bench.py              # pretty print all results
    spike ... | ./parse_bench.py --tuned      # show only tuned loops + speedup
    spike ... | ./parse_bench.py -o out.csv   # save all results to CSV
    ./parse_bench.py bench.txt --tuned        # from file
"""

import sys
import csv
import re
import argparse


def parse(lines):
    results = []
    for line in lines:
        m = re.match(r'^\s+(\S+)\s+(\d+)\s+(-?[\d.]+)\s*$', line)
        if m:
            results.append({
                'loop':     m.group(1),
                'time':     int(m.group(2)),
                'checksum': m.group(3),
            })
    return results


def add_speedup(results):
    scalar_time = {r['loop']: r['time'] for r in results if not r['loop'].endswith('_tuned')}
    for r in results:
        if r['loop'].endswith('_tuned'):
            base = r['loop'].replace('_tuned', '')
            if base in scalar_time and r['time'] > 0:
                r['speedup'] = f"{scalar_time[base] / r['time']:.2f}x"
            else:
                r['speedup'] = 'N/A'
        else:
            r['speedup'] = ''
    return results


def pretty_print(results):
    print(f"{'loop':<20} {'time':>10}  {'checksum':>16}")
    print('-' * 50)
    for r in results:
        print(f"  {r['loop']:<18} {r['time']:>10}  {r['checksum']:>16}")


def pretty_print_tuned(results):
    tuned = [r for r in results if r['loop'].endswith('_tuned')]
    if not tuned:
        print('No tuned loops found.')
        return
    print(f"{'loop':<20} {'scalar time':>12} {'tuned time':>12} {'speedup':>10}")
    print('-' * 58)
    scalar_time = {r['loop']: r['time'] for r in results if not r['loop'].endswith('_tuned')}
    for r in tuned:
        base = r['loop'].replace('_tuned', '')
        st = scalar_time.get(base, 'N/A')
        st_str = str(st) if st != 'N/A' else 'N/A'
        print(f"  {r['loop']:<18} {st_str:>12} {r['time']:>12} {r['speedup']:>10}")


def main():
    parser = argparse.ArgumentParser(description='Parse TSVC benchmark output')
    parser.add_argument('input', nargs='?', default='-',
                        help='benchmark output file, or - for stdin (default: stdin)')
    parser.add_argument('--tuned', action='store_true',
                        help='show only tuned loops with speedup ratio')
    parser.add_argument('-o', '--output', default=None,
                        help='save all results to CSV file')
    args = parser.parse_args()

    if args.input == '-':
        lines = sys.stdin.readlines()
    else:
        with open(args.input) as f:
            lines = f.readlines()

    results = parse(lines)

    if not results:
        print('No benchmark results found.', file=sys.stderr)
        sys.exit(1)

    results = add_speedup(results)

    if args.output:
        with open(args.output, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['loop', 'time', 'checksum', 'speedup'])
            writer.writeheader()
            writer.writerows(results)
        print(f'Written {len(results)} rows to {args.output}')
    elif args.tuned:
        pretty_print_tuned(results)
    else:
        pretty_print(results)


if __name__ == '__main__':
    main()