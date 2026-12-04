#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 16: annual-versus-Q1/Q2/Q3/Q4 Joint STP on IDENTICAL pixels.

Run in VS Code: python phenology/four_quarter_comparison.py
Requires: pip install rasterio numpy pandas

For each country, the *same* MODIS phenologically matched mask is used
for all four annual-quarter comparisons. The denominator is held constant:
pixels valid in annual AND ALL FOUR quarterly Joint STP rasters.

Produces:
  16_quarter_disagreement_long.csv
  16_quarter_disagreement_wide.csv
  16_matched_quarter_advantage.csv
  16_joint_STP_transitions.csv
  16_coverage_audit.csv
  16_processing_audit.json

IMPORTANT: A matching growing season does NOT guarantee lower disagreement
against the annual diagnostic. Joint STP codes are compared as nominal labels.
No ecological code interpretation is inferred. No STP is recalculated.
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
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

ROOT = WORKSPACE / 'analysis'
PHENO_ROOT = WORKSPACE / 'MCD12Q2_Phenology_Masks'
JOINT_DIR = ROOT / 'outputs' / 'joint_stp'
COUNTRY_ID_FILE = ROOT / 'outputs' / 'economic' / '08_country_id_EA250m.tif'
OUTPUT_DIR = ROOT / 'outputs' / 'phenology_robustness' / 'four_quarter_comparison'

QUARTERS = {'Q1': 'Jan_Mar', 'Q2': 'Apr_Jun', 'Q3': 'Jul_Sep', 'Q4': 'Oct_Dec'}
CASES = [
    ('Senegal', 'Q3', 'MCD12Q2_V31_Senegal_Q3_DominantCycle.tif'),
    ('Burkina Faso', 'Q3', 'MCD12Q2_V31_Burkina_Faso_Q3_DominantCycle.tif'),
    ('Ethiopia', 'Q2', 'MCD12Q2_V31_Ethiopia_Q2_DominantCycle.tif'),
    ('Mali', 'Q3', 'MCD12Q2_V31_Mali_Q3_DominantCycle.tif'),
]
BLOCK = 512
# Joint STP code zero is excluded from the analysis domain.
JOINT_ZERO_IS_NODATA = True
# Set to False only if you specifically want to include pixels with insufficient
# MODIS data in the full-domain reference. Aligned and nonaligned always require QA.
FULL_DOMAIN_REQUIRES_MODIS_FOOTPRINT = True


def same_grid(ref, ds, label):
    if (ref.crs != ds.crs or ref.transform != ds.transform or
            ref.width != ds.width or ref.height != ds.height):
        raise ValueError(f'Grid mismatch: {label}')


def valid_stp(values, ds):
    good = np.isfinite(values)
    if ds.nodata is not None and np.isfinite(ds.nodata):
        good &= values != ds.nodata
    if JOINT_ZERO_IS_NODATA:
        good &= values != 0
    return good


def pct(num, den):
    return 100.0 * num / den if den else float('nan')


def windows(r0, r1, c0, c1):
    for r in range(r0, r1, BLOCK):
        for c in range(c0, c1, BLOCK):
            yield Window(c, r, min(BLOCK, c1-c), min(BLOCK, r1-r))


def run_country(country, matched_q, filename):
    print(f'\n--- {country}: matched {matched_q} ---', flush=True)
    ph_path = PHENO_ROOT / filename
    paths = {'Annual': JOINT_DIR / 'JointSTP_Annual_EA250m.tif'}
    paths.update({q: JOINT_DIR / f'JointSTP_{name}_EA250m.tif'
                  for q, name in QUARTERS.items()})
    for p in [ph_path, COUNTRY_ID_FILE, *paths.values()]:
        if not p.is_file():
            raise FileNotFoundError(f'Input not found: {p}')

    with ExitStack() as stack:
        stp = {k: stack.enter_context(rasterio.open(p)) for k, p in paths.items()}
        ref = stp['Annual']
        cid = stack.enter_context(rasterio.open(COUNTRY_ID_FILE))
        ph = stack.enter_context(rasterio.open(ph_path))
        for k, ds in stp.items():
            same_grid(ref, ds, f'JointSTP {k}')
        same_grid(ref, cid, 'Country ID')
        if ref.crs is None or ph.crs is None:
            raise ValueError('Input raster missing CRS')
        if ph.count < 2:
            raise ValueError(f'{filename} must have bands 1=aligned and 2=sufficient_data')
        if abs(ref.res[0] - 250) > 0.01 or abs(ref.res[1] - 250) > 0.01:
            raise ValueError(f'Expected EA250m pixel grid; actual resolution: {ref.res}')
        if not ref.crs.is_projected:
            raise ValueError('STP grid must be projected to compute pixel area')
        pixel_area_ha = abs(ref.transform.a * ref.transform.e - ref.transform.b * ref.transform.d) / 10000
        bounds = transform_bounds(ph.crs, ref.crs, *ph.bounds, densify_pts=21)
        bw = from_bounds(*bounds, transform=ref.transform)
        c0, r0 = max(0, math.floor(bw.col_off)-2), max(0, math.floor(bw.row_off)-2)
        c1 = min(ref.width, math.ceil(bw.col_off+bw.width)+2)
        r1 = min(ref.height, math.ceil(bw.row_off+bw.height)+2)
        if c1 <= c0 or r1 <= r0:
            raise RuntimeError(f'No MODIS-STP overlap for {country}')

        # The phenology mask uses 0 as a legitimate value, so never mark 0 as nodata.
        vrt = stack.enter_context(WarpedVRT(
            ph, crs=ref.crs, transform=ref.transform,
            width=ref.width, height=ref.height,
            resampling=Resampling.nearest, nodata=255,
            src_nodata=ph.nodata if ph.nodata not in (None, 0) else None))

        # Determine ID using the mode of positive country IDs in MODIS footprint.
        id_counts = Counter()
        for w in windows(r0, r1, c0, c1):
            ids = cid.read(1, window=w)
            b1 = vrt.read(1, window=w)
            footprint = (vrt.dataset_mask(window=w) > 0) & (b1 != 255)
            positive = ids[footprint & (ids > 0)]
            if positive.size:
                values, counts = np.unique(positive, return_counts=True)
                id_counts.update({int(v): int(n) for v, n in zip(values, counts)})
        if not id_counts:
            raise RuntimeError(f'No country IDs found under MODIS footprint: {country}')
        main_id = id_counts.most_common(1)[0][0]
        print(f'Country ID = {main_id}; pixels/ha = {pixel_area_ha:.5f}')

        domains = ('full', 'aligned', 'nonaligned')
        counts = {d: {q: {'n': 0, 'disagree': 0, 'pairs': defaultdict(int)}
                      for q in QUARTERS} for d in domains}
        coverage = Counter()
        all_codes = {name: set() for name in stp}
        inconsistent = 0
        for w in windows(r0, r1, c0, c1):
            ids = cid.read(1, window=w)
            ph2 = vrt.read([1, 2], window=w)
            footprint = (vrt.dataset_mask(window=w) > 0) & (ph2[0] != 255)
            country_mask = footprint & (ids == main_id)
            if not np.any(country_mask):
                continue
            aligned = country_mask & (ph2[1] == 1) & (ph2[0] == 1)
            nonaligned = country_mask & (ph2[1] == 1) & (ph2[0] == 0)
            sufficient = country_mask & (ph2[1] == 1)
            inconsistent += int(np.count_nonzero(country_mask & (ph2[0] == 1) & (ph2[1] != 1)))
            vals = {k: ds.read(1, window=w) for k, ds in stp.items()}
            # IMPORTANT: identical denominator for all Q1-Q4 comparisons.
            common = country_mask.copy()
            for k, ds in stp.items():
                common &= valid_stp(vals[k], ds)
            coverage['country_pixels'] += int(country_mask.sum())
            coverage['modis_sufficient_pixels'] += int(sufficient.sum())
            coverage['modis_aligned_pixels'] += int(aligned.sum())
            coverage['modis_nonaligned_pixels'] += int(nonaligned.sum())
            coverage['modis_insufficient_pixels'] += int((country_mask & ~sufficient).sum())
            coverage['five_window_common_pixels'] += int(common.sum())
            coverage['five_window_common_aligned_pixels'] += int((common & aligned).sum())
            coverage['five_window_common_nonaligned_pixels'] += int((common & nonaligned).sum())
            coverage['five_window_common_insufficient_pixels'] += int((common & ~sufficient).sum())
            for domain, domain_mask in (('full', country_mask), ('aligned', aligned),
                                        ('nonaligned', nonaligned)):
                use = common & domain_mask
                n = int(use.sum())
                if not n:
                    continue
                av = vals['Annual'][use].astype(np.int64)
                all_codes['Annual'].update(np.unique(av).tolist())
                for q in QUARTERS:
                    qv = vals[q][use].astype(np.int64)
                    all_codes[q].update(np.unique(qv).tolist())
                    item = counts[domain][q]
                    item['n'] += n
                    item['disagree'] += int(np.count_nonzero(av != qv))
                    pairs, ns = np.unique(np.stack([av, qv], axis=1), axis=0,
                                          return_counts=True)
                    for (a, b), count in zip(pairs, ns):
                        item['pairs'][(int(a), int(b))] += int(count)

        if inconsistent:
            raise RuntimeError(f'{country}: {inconsistent} MODIS aligned pixels have insufficient QA')
        if not counts['aligned'][matched_q]['n']:
            raise RuntimeError(f'{country}: no valid 5-window common pixels in matched domain')

        long_rows, transition_rows = [], []
        for domain in domains:
            for q in QUARTERS:
                item = counts[domain][q]
                n, disag = item['n'], item['disagree']
                long_rows.append({
                    'country': country, 'matched_quarter': matched_q,
                    'tested_quarter': q, 'is_phenologically_matched': q == matched_q,
                    'domain': domain, 'common_pixels': n,
                    'common_area_ha': n * pixel_area_ha,
                    'disagreement_pixels': disag,
                    'disagreement_pct': pct(disag, n),
                    'agreement_pct': pct(n-disag, n),
                })
                for (ac, qc), count in sorted(item['pairs'].items()):
                    transition_rows.append({
                        'country': country, 'matched_quarter': matched_q,
                        'tested_quarter': q, 'domain': domain,
                        'annual_code': ac, 'quarter_code': qc,
                        'pixels': count, 'area_ha': count * pixel_area_ha,
                        'pct_of_common_domain': pct(count, n),
                    })
        cov = {'country': country, 'matched_quarter': matched_q,
               'country_id': main_id, 'pixel_area_ha': pixel_area_ha,
               'modis_file': filename}
        for k, n in coverage.items():
            cov[k] = n
            cov[k.replace('_pixels', '_ha')] = n * pixel_area_ha
        cov['aligned_share_of_sufficient_pct'] = pct(
            coverage['modis_aligned_pixels'], coverage['modis_sufficient_pixels'])
        cov['five_window_common_share_of_aligned_pct'] = pct(
            coverage['five_window_common_aligned_pixels'], coverage['modis_aligned_pixels'])
        audit = {'country': country, 'matched_quarter': matched_q,
                 'country_id_candidates': dict(id_counts),
                 'joint_zero_excluded': JOINT_ZERO_IS_NODATA,
                 'joint_codes_observed': {k: sorted(v) for k, v in all_codes.items()},
                 'joint_nodata': {k: ds.nodata for k, ds in stp.items()},
                 'modis_band_descriptions': ph.descriptions,
                 'stp_crs': str(ref.crs), 'modis_crs': str(ph.crs),
                 'pixel_area_ha': pixel_area_ha}
        for q in QUARTERS:
            item = counts['aligned'][q]
            print(f'  aligned Annual vs {q}: {pct(item["disagree"], item["n"]):.2f}% '
                  f'(n={item["n"]:,})' + ('  <-- matched' if q == matched_q else ''))
        return long_rows, transition_rows, cov, audit


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    long_rows, transitions, coverages, audits = [], [], [], []
    for case in CASES:
        a, b, c, d = run_country(*case)
        long_rows.extend(a)
        transitions.extend(b)
        coverages.append(c)
        audits.append(d)
    df = pd.DataFrame(long_rows)
    df.to_csv(OUTPUT_DIR / '16_quarter_disagreement_long.csv', index=False)
    pd.DataFrame(transitions).to_csv(OUTPUT_DIR / '16_joint_STP_transitions.csv', index=False)
    pd.DataFrame(coverages).to_csv(OUTPUT_DIR / '16_coverage_audit.csv', index=False)
    with (OUTPUT_DIR / '16_processing_audit.json').open('w', encoding='utf-8') as f:
        json.dump(audits, f, indent=2, default=str)

    # Main comparison: all four quarters within the SAME aligned pixels.
    aligned = df.loc[df.domain == 'aligned'].copy()
    wide = aligned.pivot(index=['country', 'matched_quarter', 'common_pixels', 'common_area_ha'],
                         columns='tested_quarter', values='disagreement_pct').reset_index()
    wide.columns.name = None
    wide = wide[['country', 'matched_quarter', 'common_pixels', 'common_area_ha',
                 'Q1', 'Q2', 'Q3', 'Q4']]
    wide['matched_disagreement_pct'] = wide.apply(
        lambda r: r[r['matched_quarter']], axis=1)
    wide['lowest_disagreement_quarter'] = wide[['Q1', 'Q2', 'Q3', 'Q4']].idxmin(axis=1)
    wide['matched_is_lowest'] = wide['matched_quarter'] == wide['lowest_disagreement_quarter']
    wide['other_quarters_mean_pct'] = wide.apply(
        lambda r: np.mean([r[q] for q in QUARTERS if q != r['matched_quarter']]), axis=1)
    wide['matched_minus_other_mean_pp'] = (wide['matched_disagreement_pct'] -
                                           wide['other_quarters_mean_pct'])
    wide['matched_minus_best_other_pp'] = wide.apply(
        lambda r: r['matched_disagreement_pct'] -
        min(r[q] for q in QUARTERS if q != r['matched_quarter']), axis=1)
    wide.to_csv(OUTPUT_DIR / '16_quarter_disagreement_wide.csv', index=False)

    # Secondary reference: all-five-window common pixels in each country,
    # compared with phenology-aligned subset; distinct spatial populations.
    full = df.loc[df.domain == 'full', ['country', 'tested_quarter', 'disagreement_pct']].rename(
        columns={'disagreement_pct': 'full_disagreement_pct'})
    aligned2 = aligned[['country', 'matched_quarter', 'tested_quarter',
                        'disagreement_pct']].rename(
        columns={'disagreement_pct': 'aligned_disagreement_pct'})
    contrast = aligned2.merge(full, on=['country', 'tested_quarter'])
    contrast['aligned_minus_full_pp'] = (contrast['aligned_disagreement_pct'] -
                                          contrast['full_disagreement_pct'])
    contrast.to_csv(OUTPUT_DIR / '16_matched_quarter_advantage.csv', index=False)
    print('\nMAIN RESULTS: all quarters evaluated on identical aligned pixels')
    print(wide[['country', 'matched_quarter', 'Q1', 'Q2', 'Q3', 'Q4',
                'matched_is_lowest', 'matched_minus_other_mean_pp']].to_string(index=False))
    print(f'\nSaved outputs to: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()

# %%
