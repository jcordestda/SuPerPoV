#!/usr/bin/env python3
"""Check SuPerPoV's homegrown persistence against GUDHI, and time every engine.

Run it from the SuPerPoV folder on one or more winter files (any pressures):
    python benchmarks/compare_homegrown.py --files "..\\gph_10hPa\\gph_10hPa_1965.txt"
    python benchmarks/compare_homegrown.py --files ../gph_*hPa/*1979*.txt --original-every 10

For every date in each file it computes both full persistence diagrams (polar
disk and doubled grid) with the homegrown code and with GUDHI, and checks that
every bar is identical and that depths, split and displacement scores agree to
3 decimal places. ``--original-every N`` also runs the original published
``compute_data`` (extended persistence, a few seconds per call) on every Nth
date. Timings are per day on an already prepared analyzer, so file reading and
triangulation are not included. GUDHI is needed only to run this check.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from superpov import persistence  # noqa: E402
from superpov.compute import DailyAnalyzer  # noqa: E402

RESOLUTION = (46, 180)
DECIMALS = 3


def original_function():
    import gudhi as gd
    from scipy.spatial import Delaunay
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import profile_cpu
    dependencies = {'pd': pd, 'np': np, 'gd': gd, 'Delaunay': Delaunay}
    return profile_cpu.compile_functions(profile_cpu.SOURCE_PATH.read_text(), dependencies)['compute_data']


def score_gap(left, right):
    """Largest absolute difference between two [depths, split, disp] results."""
    if len(left[0]) != len(right[0]):
        return float('inf')
    gaps = [abs(a - b) for a, b in zip(left[0], right[0])]
    gaps += [abs(left[1] - right[1]), abs(left[2] - right[2])]
    return max(gaps)


def timed(function, *args):
    started = time.perf_counter()
    result = function(*args)
    return result, time.perf_counter() - started


def check_file(path, every, original_every, original):
    dates = pd.read_csv(path, sep='\t', usecols=['# date'])['# date'].unique().tolist()[::every]
    files = [path]
    engines = {'homegrown': DailyAnalyzer(RESOLUTION, method='homegrown'),
               'gudhi': DailyAnalyzer(RESOLUTION, method='direct')}
    for engine in engines.values():  # Load the file and build the meshes once.
        engine.analyze(dates[0], files)
    times = {name: [] for name in list(engines) + ['homegrown_python']}
    report = {'file': str(path), 'dates': len(dates), 'bar_mismatches': [], 'score_mismatches': [],
              'max_score_gap': 0., 'original_checked': 0, 'original_mismatches': [],
              'max_original_gap': 0., 'tied_leading_bars': 0}
    for number, date in enumerate(dates):
        results = {}
        for name, engine in engines.items():
            results[name], seconds = timed(engine.analyze, date, files)
            times[name].append(seconds)
        with patch.object(persistence, '_BACKEND', 'python'), patch.object(persistence, '_COMPILED', None):
            python_result, seconds = timed(engines['homegrown'].analyze, date, files)
        times['homegrown_python'].append(seconds)
        (bars, scores), (reference_bars, reference) = results['homegrown'], results['gudhi']
        if bars != reference_bars or python_result[0] != reference_bars:
            report['bar_mismatches'].append(date)
        polar = bars[0]
        if len(polar) > 1 and polar[0][0] - polar[0][1] == polar[1][0] - polar[1][1]:
            report['tied_leading_bars'] += 1
        if scores.get('empty_cyl') or reference.get('empty_cyl'):
            if scores.get('empty_cyl') != reference.get('empty_cyl'):
                report['score_mismatches'].append(date)
            continue
        mine = [scores['depths'], scores['split'], scores['disp']]
        gap = score_gap(mine, [reference['depths'], reference['split'], reference['disp']])
        report['max_score_gap'] = max(report['max_score_gap'], gap)
        if gap >= .5 * 10 ** -DECIMALS:
            report['score_mismatches'].append(date)
        if original_every and number % original_every == 0:
            expected = original(date, [str(path)], RESOLUTION)
            gap = score_gap(mine, [list(expected[0]), expected[1], expected[2]])
            report['original_checked'] += 1
            report['max_original_gap'] = max(report['max_original_gap'], gap)
            if gap >= .5 * 10 ** -DECIMALS:
                report['original_mismatches'].append(date)
    report['median_ms_per_day'] = {name: 1000 * statistics.median(values)
                                   for name, values in times.items() if values}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--files', nargs='+', required=True, type=Path, help='Winter TSV files')
    parser.add_argument('--every', type=int, default=1, help='Check every Nth date (default: all)')
    parser.add_argument('--original-every', type=int, default=0,
                        help='Also compare with the original published function every Nth checked date')
    parser.add_argument('--json', type=Path, help='Write the full report here')
    args = parser.parse_args()
    original = original_function() if args.original_every else None
    print('Homegrown scan runs on:', persistence.backend())
    reports = []
    for path in args.files:
        report = check_file(path, max(args.every, 1), args.original_every, original)
        reports.append(report)
        speed = ', '.join(f'{name} {value:.1f} ms' for name, value in report['median_ms_per_day'].items())
        verdict = 'OK' if not (report['bar_mismatches'] or report['score_mismatches']
                               or report['original_mismatches']) else 'MISMATCH'
        print(f"{verdict}  {path.name}: {report['dates']} dates, largest score gap "
              f"{report['max_score_gap']:.1e}, {report['tied_leading_bars']} tied leading bars"
              + (f", original checked on {report['original_checked']} dates "
                 f"(largest gap {report['max_original_gap']:.1e})" if report['original_checked'] else ''))
        print('    per day:', speed)
        for key in ('bar_mismatches', 'score_mismatches', 'original_mismatches'):
            if report[key]:
                print('    ' + key.replace('_', ' ') + ':', ', '.join(report[key][:10]))
    if args.json:
        args.json.write_text(json.dumps(reports, indent=1))
    failed = any(r['bar_mismatches'] or r['score_mismatches'] or r['original_mismatches'] for r in reports)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
