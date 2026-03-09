"""
TSVC benchmark output parser — library module.

Parsing and speedup calculation only.
For running benchmarks and displaying results, use run_bench.py.
"""

import re


def parse(lines):
    """Parse benchmark output lines into a list of result dicts."""
    results = []
    for line in lines:
        m = re.match(r'^\s+(\S+)\s+(\d+)\s+(-?[\d.]+|nan|inf|-inf)\s*$', line)
        if m:
            results.append({
                'loop':     m.group(1),
                'time':     int(m.group(2)),
                'checksum': m.group(3),
                'speedup':  '',
            })
    return results


def add_speedup(results):
    """Annotate each tuned loop record with speedup relative to its scalar counterpart."""
    scalar_time = {r['loop']: r['time'] for r in results if not r['loop'].endswith('_tuned')}
    for r in results:
        if r['loop'].endswith('_tuned'):
            base = r['loop'].replace('_tuned', '')
            if base in scalar_time and r['time'] > 0:
                r['speedup'] = f"{scalar_time[base] / r['time']:.2f}x"
            else:
                r['speedup'] = 'N/A'
    return results