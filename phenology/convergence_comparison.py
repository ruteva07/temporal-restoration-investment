#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STAGE 17 | Phenology-restricted convergence disagreement.

Purpose
-------
Compare Annual with each quarterly observation window on the SAME independently
identified MODIS MCD12Q2 phenological domain for four selected countries.
Compute three binary outcomes (degradation, historical recovery, either), plus
three-category transitions (neither / degradation / recovery).

Authoritative ecological definitions (state3yr_config.py):
  DEGRADATION: recent State==1 AND Trend==1 AND Performance in (1,2)
  RECOVERY:    baseline State==1 AND Trend==3 AND Performance in (4,5)

CRITICAL: recovery uses BASELINE State (2001-2003), not recent State. JointSTP
integer codes alone cannot be used to infer recovery. This script reads the
original State, Trend, and Performance rasters and does not recalculate STP.

Domain and denominators
-----------------------
The Stage-16 five-window valid JointSTP domain is retained as the reference,
then intersected with valid recent State, baseline State, Trend and Performance
for ALL FIVE WINDOWS. This additional complete-case requirement may reduce the
Stage-16 denominator. The difference is explicitly audited; percentages are
never represented as if the two denominators were identical.

Run
---
  python phenology/convergence_comparison.py
  python phenology/convergence_comparison.py --matched-only
  python phenology/convergence_comparison.py --root /path/to/analysis --pheno-root /path/to/masks

Requirements: numpy, pandas, rasterio. No PyYAML dependency.
Outputs (in outputs/phenology_robustness/four_quarter_comparison):
  17_convergence_disagreement_all_quarters.csv
  17_convergence_disagreement_matched.csv
  17_three_class_convergence_transitions.csv
  17_three_class_matched.csv
  17_denominator_audit.csv
  17_methods_and_results_guide.txt
  17_processing_audit.json

The combined BINARY union considers degradation OR recovery vs neither;
a direct degradation->recovery switch is therefore NOT union disagreement.
The three-class measure counts that reversal. Both measures are reported.
This is a small selected-case robustness test, NOT a fix for fixed quarters.
"""
#%%
from __future__ import annotations

# Resolve shared workspace paths independently of the working directory.
import sys
from pathlib import Path
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from src.release_paths import WORKSPACE

import argparse
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
#%%
DEFAULT_ROOT = WORKSPACE / 'analysis'
DEFAULT_PHENO = WORKSPACE / 'MCD12Q2_Phenology_Masks'
QUARTERS = {'Q1': 'Jan_Mar', 'Q2': 'Apr_Jun', 'Q3': 'Jul_Sep', 'Q4': 'Oct_Dec'}
CASES = [
    ('Senegal', 'Q3', 'MCD12Q2_V31_Senegal_Q3_DominantCycle.tif'),
    ('Burkina Faso', 'Q3', 'MCD12Q2_V31_Burkina_Faso_Q3_DominantCycle.tif'),
    ('Ethiopia', 'Q2', 'MCD12Q2_V31_Ethiopia_Q2_DominantCycle.tif'),
    ('Mali', 'Q3', 'MCD12Q2_V31_Mali_Q3_DominantCycle.tif'),
]
WINDOWS = {'Annual': 'Annual', **QUARTERS}
BLOCK = 512
LABELS = {0: 'Neither convergence', 1: 'Convergent degradation',
          2: 'Convergent historical recovery'}


def pct(num, den):
    return 100.0 * num / den if den else float('nan')


def ratio(num, den):
    return num / den if den else float('nan')


def check_grid(ref, other, name):
    if (ref.crs != other.crs or ref.transform != other.transform or
            ref.width != other.width or ref.height != other.height):
        raise ValueError(f'Grid mismatch: {name}. No STP raster resampling is permitted.')


def valid(arr, ds, allowed=None):
    mask = np.isfinite(arr)
    if ds.nodata is not None and np.isfinite(ds.nodata):
        mask &= arr != ds.nodata
    if allowed is not None:
        mask &= np.isin(arr, allowed)
    else:
        mask &= arr > 0  # JointSTP: zero is NoData.
    return mask


def windows(r0, r1, c0, c1):
    for row in range(r0, r1, BLOCK):
        for col in range(c0, c1, BLOCK):
            yield Window(col, row, min(BLOCK, c1-col), min(BLOCK, r1-row))


def paths_for(root, input_root):
    paths = {}
    for key, name in WINDOWS.items():
        paths[key] = {
            'joint': root / 'outputs' / 'joint_stp' / f'JointSTP_{name}_EA250m.tif',
            'recent': (input_root.parent / 'Codes' / 'Africa' / 'STATE_3year_Consensus' /
                       name / f'State3yr_Recent_2020_2022_ecological_parametric_{name}_EA250m.tif'),
            'baseline': (input_root.parent / 'Codes' / 'Africa' / 'STATE_3year_Consensus' /
                         name / f'State3yr_Baseline_2001_2003_ecological_parametric_{name}_EA250m.tif'),
            'trend': (input_root / 'TREND' / name /
                      f'TrendNDVI_Trend_2001_2022_TrendDirection3Class_PMKNW_{name}_EA250m.tif'),
            'performance': (input_root / 'PEFORM' / name /
                            f'PerfNDVI_Performance_2022_vs_Baseline_Performance_class_5bin_{name}_EA250m.tif'),
        }
    return paths


def metric(counts, label, state, area):
    # counts: (annual diagnosis, quarterly diagnosis) -> pixel count.
    yes_a = lambda k: (k[0] in state)
    yes_q = lambda k: (k[1] in state)
    retained = sum(n for k, n in counts.items() if yes_a(k) and yes_q(k))
    a_only = sum(n for k, n in counts.items() if yes_a(k) and not yes_q(k))
    q_only = sum(n for k, n in counts.items() if not yes_a(k) and yes_q(k))
    neither = sum(n for k, n in counts.items() if not yes_a(k) and not yes_q(k))
    n = retained + a_only + q_only + neither
    union = retained + a_only + q_only
    return dict(diagnosis=label, common_pixels=n, common_ha=n*area,
                annual_positive_pixels=retained+a_only,
                quarter_positive_pixels=retained+q_only,
                retained_positive_pixels=retained, annual_only_pixels=a_only,
                quarter_only_pixels=q_only, neither_positive_pixels=neither,
                status_disagreement_pixels=a_only+q_only,
                status_disagreement_pct=pct(a_only+q_only, n),
                annual_prevalence_pct=pct(retained+a_only, n),
                quarter_prevalence_pct=pct(retained+q_only, n),
                retained_pct_of_annual=pct(retained, retained+a_only),
                jaccard=ratio(retained, union),
                disagreement_pct_of_union=pct(a_only+q_only, union),
                annual_positive_ha=(retained+a_only)*area,
                quarter_positive_ha=(retained+q_only)*area,
                retained_positive_ha=retained*area,
                annual_only_ha=a_only*area, quarter_only_ha=q_only*area,
                status_disagreement_ha=(a_only+q_only)*area)


def run_case(country, matched, filename, root, pheno_root, input_root, country_id, matched_only):
    ph_path = pheno_root / filename
    country_path = root / 'outputs' / 'economic' / '08_country_id_EA250m.tif'
    files = paths_for(root, input_root)
    required = [ph_path, country_path] + [p for d in files.values() for p in d.values()]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('Required inputs missing:\n' + '\n'.join(missing))

    with ExitStack() as stack:
        ds = {k: {kind: stack.enter_context(rasterio.open(path))
                  for kind, path in kinds.items()} for k, kinds in files.items()}
        ref = ds['Annual']['joint']
        cid = stack.enter_context(rasterio.open(country_path))
        ph = stack.enter_context(rasterio.open(ph_path))
        for key, sources in ds.items():
            for kind, source in sources.items():
                check_grid(ref, source, f'{key}/{kind}')
        check_grid(ref, cid, 'CountryID')
        if ref.crs is None or ph.crs is None or not ref.crs.is_projected:
            raise ValueError('Projected STP CRS and MODIS CRS are required.')
        if ph.count < 2:
            raise ValueError(f'{ph_path}: bands 1=aligned, 2=sufficient_data required.')
        area = abs(ref.transform.a*ref.transform.e-ref.transform.b*ref.transform.d)/10000
        if not np.isclose(area, 6.25, atol=0.001):
            raise ValueError(f'Expected 250m grid (6.25 ha), found {area} ha.')
        bounds = transform_bounds(ph.crs, ref.crs, *ph.bounds, densify_pts=21)
        bw = from_bounds(*bounds, transform=ref.transform)
        c0, r0 = max(0, math.floor(bw.col_off)-2), max(0, math.floor(bw.row_off)-2)
        c1, r1 = min(ref.width, math.ceil(bw.col_off+bw.width)+2), min(ref.height, math.ceil(bw.row_off+bw.height)+2)
        if c1 <= c0 or r1 <= r0:
            raise ValueError(f'{country}: no mask-grid overlap.')
        vrt = stack.enter_context(WarpedVRT(
            ph, crs=ref.crs, transform=ref.transform,
            width=ref.width, height=ref.height,
            resampling=Resampling.nearest, nodata=255,
            src_nodata=ph.nodata if ph.nodata not in (None, 0) else None))

        # The country ID is taken from Stage-16 audit, not inferred from geography.
        qkeys = [matched] if matched_only else list(QUARTERS)
        matrices = {q: defaultdict(int) for q in qkeys}
        audit = Counter()
        for w in windows(r0, r1, c0, c1):
            ids = cid.read(1, window=w)
            phv = vrt.read([1, 2], window=w)
            footprint = (vrt.dataset_mask(window=w) > 0) & (phv[0] != 255)
            country_mask = footprint & (ids == country_id)
            aligned = country_mask & (phv[0] == 1) & (phv[1] == 1)
            if not aligned.any():
                continue
            audit['aligned_modis_pixels'] += int(aligned.sum())
            if np.any(country_mask & (phv[0] == 1) & (phv[1] != 1)):
                raise ValueError(f'{country}: aligned MODIS pixels without sufficient-data QA.')
            vals = {k: {kind: source.read(1, window=w)
                        for kind, source in sources.items()} for k, sources in ds.items()}
            joint_common = aligned.copy()
            for key in WINDOWS:
                joint_common &= valid(vals[key]['joint'], ds[key]['joint'])
            audit['stage16_aligned_joint_common_pixels'] += int(joint_common.sum())
            complete = joint_common.copy()
            for key in WINDOWS:
                for kind, allowed in [('recent', range(1, 8)), ('baseline', range(1, 8)),
                                      ('trend', (1, 2, 3)), ('performance', (1, 2, 3, 4, 5))]:
                    complete &= valid(vals[key][kind], ds[key][kind], allowed)
            audit['complete_case_pixels'] += int(complete.sum())
            if not complete.any():
                continue
            status = {}
            for key in ['Annual', *qkeys]:
                v = vals[key]
                degrade = ((v['recent'][complete] == 1) & (v['trend'][complete] == 1) &
                           np.isin(v['performance'][complete], (1, 2)))
                recovery = ((v['baseline'][complete] == 1) & (v['trend'][complete] == 3) &
                            np.isin(v['performance'][complete], (4, 5)))
                if np.any(degrade & recovery):
                    raise ValueError(f'{country}/{key}: mutually exclusive diagnoses overlap.')
                status[key] = np.select([degrade, recovery], [1, 2], default=0).astype(np.int8)
            for q in qkeys:
                pairs, counts = np.unique(np.stack([status['Annual'], status[q]], axis=1),
                                          axis=0, return_counts=True)
                for (a, b), n in zip(pairs, counts):
                    matrices[q][(int(a), int(b))] += int(n)

    if audit['complete_case_pixels'] == 0:
        raise RuntimeError(f'{country}: zero complete-case phenologically aligned pixels.')
    rows, transitions = [], []
    for q in qkeys:
        counts = matrices[q]
        n = sum(counts.values())
        if n != audit['complete_case_pixels']:
            raise AssertionError(f'{country}/{q}: denominator differs across quarters.')
        common = dict(country=country, matched_quarter=matched, tested_quarter=q,
                      domain='aligned', is_phenologically_matched=q == matched,
                      pixel_area_ha=area)
        for label, states in [('Convergent degradation', {1}),
                              ('Convergent historical recovery', {2}),
                              ('Either convergence (binary union)', {1, 2})]:
            rows.append({**common, **metric(counts, label, states, area)})
        for a in LABELS:
            for b in LABELS:
                count = counts.get((a, b), 0)
                transitions.append({**common, 'annual_diagnosis_code': a,
                                    'annual_diagnosis': LABELS[a],
                                    'quarter_diagnosis_code': b,
                                    'quarter_diagnosis': LABELS[b],
                                    'pixels': count, 'area_ha': count*area,
                                    'pct_of_common_domain': pct(count, n)})
        dr = counts.get((1, 2), 0)
        rd = counts.get((2, 1), 0)
        three_dis = sum(v for (a, b), v in counts.items() if a != b)
        rows.append({**common, 'diagnosis': 'Three-class convergence (incl. reversals)',
                     'common_pixels': n, 'common_ha': n*area,
                     'status_disagreement_pixels': three_dis,
                     'status_disagreement_pct': pct(three_dis, n),
                     'status_disagreement_ha': three_dis*area,
                     'degradation_to_recovery_pixels': dr,
                     'recovery_to_degradation_pixels': rd,
                     'direct_reversal_pixels': dr+rd,
                     'direct_reversal_pct': pct(dr+rd, n),
                     'direct_reversal_ha': (dr+rd)*area})
    return rows, transitions, dict(country=country, matched_quarter=matched,
                                   country_id=country_id, pixel_area_ha=area,
                                   **dict(audit),
                                   extra_excluded_pixels=(audit['stage16_aligned_joint_common_pixels']-
                                                          audit['complete_case_pixels']),
                                   extra_excluded_pct=pct(
                                       audit['stage16_aligned_joint_common_pixels']-
                                       audit['complete_case_pixels'],
                                       audit['stage16_aligned_joint_common_pixels']))


def write_guide(path, denominator_df, matched_only):
    txt = '''STAGE 17 — CONVERGENCE-SPECIFIC PHENOLOGICAL ROBUSTNESS\n
PURPOSE\nIndependently phenology-aligned areas in four selected country–quarter cases.\nAnnual vs quarter; no ecological inference from raw JointSTP integer codes.\n
AUTHORITATIVE CLASSIFICATION (state3yr_config.py)\nConvergent degradation: recent State=1 (Persistent Poor), Trend=1\n(confirmed decline), Performance=1 or 2 (strong/moderate loss).\nHistorical recovery signal: BASELINE State=1 (Persistent Poor in 2001–03),\nTrend=3 (confirmed improvement), Performance=4 or 5 (moderate/strong gain).\nBaseline State is NOT interchangeable with recent State.\n
SPATIAL DESIGN\nMCD12Q2 phenology mask: aligned=1 AND sufficient_data=1;\nnearest-neighbour to the original equal-area 250m STP grid. Country IDs\nare taken from Stage 16 coverage audit. Same MODIS aligned domain is used\nfor all quarters; the selected matched quarter is explicitly flagged.\n
DENOMINATOR AND VALIDITY\nStage-16 reference: valid Annual and all four quarterly JointSTP rasters.\nStage-17 complete-case: additionally valid baseline State, recent State,\nTrend and Performance in Annual and all four quarters. This may exclude\nadditional pixels; see 17_denominator_audit.csv. All percentages in Stage 17\nuse the Stage-17 complete-case denominator, NOT the unadjusted Stage-16 N.\n
MEASURES\nBinary status disagreement = (Annual-only + Quarter-only) / all valid pixels.\nRetention = both positive / Annual positive.\nJaccard = both positive / positive in either window.\nBinary combined = degradation OR recovery versus neither. A degradation-to-\nrecovery reversal counts as combined POSITIVE in both and is NOT binary-union\ndisagreement. Three-class disagreement counts any transition among neither,\ndegradation, and recovery, including direct degradation/recovery reversals.\nThe 3x3 transition table gives exact directions of change.\n
INTERPRETATION LIMITS\nThis is a targeted four-case robustness check, not a representative\ncontinental estimate and not a correction of fixed calendar-quarter bias.\nThe annual assessment is not a ground-truth ecological reference.\nPhenology is measured in 2015–2022 and need not represent every year in the\n2001–2022 STP trend. No inference of actual ecological reversal from a\nclassification transition without additional evidence.\n
INPUTS\nStage 16 JointSTP rasters, Stage 16 country-ID raster and coverage audit,\noriginal State3yr Baseline/Recent, Trend direction and Performance rasters,\nMCD12Q2 country-quarter masks. All STP rasters require exact alignment.\nNo source raster is modified. No STP metric is recomputed.\n
OUTPUTS\n17_convergence_disagreement_all_quarters.csv: 4 diagnostics x each quarter.\n17_convergence_disagreement_matched.csv: matched-quarter subset.\n17_three_class_convergence_transitions.csv: 3x3 transition counts per quarter.\n17_three_class_matched.csv: matched-quarter 3x3 transitions.\n17_denominator_audit.csv: original JointSTP N vs complete-case N.\n17_processing_audit.json: run settings, input paths, counts.\n
''' + ('RUN MODE: matched quarter only\n' if matched_only else 'RUN MODE: all four quarters\n')
    txt += '\nDENOMINATOR AUDIT\n' + denominator_df.to_string(index=False) + '\n'
    path.write_text(txt, encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--pheno-root', type=Path, default=DEFAULT_PHENO)
    p.add_argument('--input-root', type=Path, default=None,
                   help='Directory containing TREND/ and PEFORM/ (default: root.parent/Produc_metrics)')
    p.add_argument('--matched-only', action='store_true')
    args = p.parse_args()
    root, pheno_root = args.root, args.pheno_root
    input_root = args.input_root or root.parent / 'Produc_metrics'
    out = root / 'outputs' / 'phenology_robustness' / 'four_quarter_comparison'
    coverage_path = out / '16_coverage_audit.csv'
    if not coverage_path.is_file():
        raise FileNotFoundError(f'Stage 16 coverage audit required: {coverage_path}')
    coverage = pd.read_csv(coverage_path)
    if coverage.country.duplicated().any():
        raise ValueError('Stage 16 coverage audit has duplicate country rows.')
    results, matrices, audits = [], [], []
    for country, matched, filename in CASES:
        selected = coverage.loc[coverage.country == country]
        if len(selected) != 1 or selected.iloc[0]['matched_quarter'] != matched:
            raise ValueError(f'Unexpected/missing Stage 16 audit entry: {country}')
        row = selected.iloc[0]
        print(f'Processing {country} (phenologically matched {matched})...', flush=True)
        r, t, a = run_case(country, matched, filename, root, pheno_root,
                           input_root, int(row.country_id), args.matched_only)
        expected = int(row.five_window_common_aligned_pixels)
        observed = int(a['stage16_aligned_joint_common_pixels'])
        if observed != expected:
            raise ValueError(f'{country}: Stage 16 aligned denominator mismatch: '
                             f'recomputed={observed}, Stage16={expected}. '
                             'Inputs or processing domains have changed.')
        results.extend(r)
        matrices.extend(t)
        a['stage16_reported_pixels'] = expected
        audits.append(a)
        print(f'  Stage16 N={expected:,}; Stage17 N={a["complete_case_pixels"]:,}; '
              f'extra excluded={a["extra_excluded_pixels"]:,}', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(results)
    transitions = pd.DataFrame(matrices)
    audit_frame = pd.DataFrame(audits)
    frame.to_csv(out / '17_convergence_disagreement_all_quarters.csv', index=False)
    frame.loc[frame.is_phenologically_matched].to_csv(
        out / '17_convergence_disagreement_matched.csv', index=False)
    transitions.to_csv(out / '17_three_class_convergence_transitions.csv', index=False)
    transitions.loc[transitions.is_phenologically_matched].to_csv(
        out / '17_three_class_matched.csv', index=False)
    audit_frame.to_csv(out / '17_denominator_audit.csv', index=False)
    write_guide(out / '17_methods_and_results_guide.txt', audit_frame, args.matched_only)
    manifest = {'purpose': 'phenology-aligned Annual vs quarter convergence diagnosis',
                'definitions': {'degradation': 'recent==1 & trend==1 & performance in (1,2)',
                                'recovery': 'baseline==1 & trend==3 & performance in (4,5)'},
                'root': str(root), 'pheno_root': str(pheno_root),
                'input_root': str(input_root), 'matched_only': args.matched_only,
                'cases': [dict(country=c, matched_quarter=q, phenology_file=f)
                          for c, q, f in CASES],
                'denominator_audit': audits,
                'note': 'Stage17 complete-case denominator may be smaller than Stage16; '
                        'binary union does not count direct degradation/recovery reversals.'}
    (out / '17_processing_audit.json').write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')
    print('\nMATCHED QUARTER SUMMARY')
    print(frame.loc[frame.is_phenologically_matched,
                    ['country', 'diagnosis', 'common_pixels', 'status_disagreement_pct']]
          .to_string(index=False))
    print(f'\nSaved outputs to {out}')


if __name__ == '__main__':
    main()

# %%
