#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 15 — independent MCD12Q2 phenology restriction of existing STP outputs.

Run: python phenology/matched_quarter_robustness.py
Install: pip install numpy pandas rasterio

No STP or patch filtering is recalculated. Comparisons are paired on identical
pixels. Joint-STP class codes are treated as nominal categories, NOT decoded.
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

from contextlib import ExitStack
from pathlib import Path
import csv
import json
import math
import warnings

import numpy as np
import pandas as pd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds
from rasterio.warp import transform_bounds
#%%
ROOT = WORKSPACE / 'analysis'
PHENO_ROOT = WORKSPACE / 'MCD12Q2_Phenology_Masks'
OUTPUT = ROOT / 'outputs' / 'phenology_robustness'
JOINT_DIR = ROOT / 'outputs' / 'joint_stp'
ECON_DIR = ROOT / 'outputs' / 'economic'

# True: use existing eligible footprint as is (no re-running patch filter).
RUN_ECONOMIC = True
# Do not assume zero is a valid joint class. Print discovered classes in audit.
JOINT_ZERO_IS_NODATA = True
# Raster outputs of the existing economic workflow: 0=not eligible, 1/4/5/6=LULC.
ELIGIBLE_CODES = (1, 4, 5, 6)
COST_USD_HA = {1: 897.07, 4: 185.26, 5: 631.17, 6: 631.17}
PIXEL_AREA_HA = 6.25  # EA250m grid: verify from raster transform
BLOCK = 512
# Geographic extent of each MODIS mask limits processing to the selected country.
# Country-ID raster is additionally used as a positive-ID check, not a named lookup.
CASES = [
    ('Senegal', 'Jul_Sep', 'Q3', 'MCD12Q2_V31_Senegal_Q3_DominantCycle.tif'),
    ('Burkina Faso', 'Jul_Sep', 'Q3', 'MCD12Q2_V31_Burkina_Faso_Q3_DominantCycle.tif'),
    ('Ethiopia', 'Apr_Jun', 'Q2', 'MCD12Q2_V31_Ethiopia_Q2_DominantCycle.tif'),
    ('Mali', 'Jul_Sep', 'Q3', 'MCD12Q2_V31_Mali_Q3_DominantCycle.tif'),
]


def check_grid(a, b, name):
    if a.crs != b.crs or a.transform != b.transform or a.width != b.width or a.height != b.height:
        raise ValueError(f'Grid mismatch for {name}. Inputs must share exact EA250m grid.')


def valid_joint(a, nodata, mask):
    ok = mask & np.isfinite(a)
    if nodata is not None and not (isinstance(nodata, float) and np.isnan(nodata)):
        ok &= a != nodata
    if JOINT_ZERO_IS_NODATA:
        ok &= a != 0
    return ok


def area(n):
    return float(n) * PIXEL_AREA_HA


def safe_div(a, b):
    return float(a) / float(b) if b else np.nan


def summary_from_counts(n, disagreement, matrix, a_eligible, q_eligible, both, only_a, only_q,
                        cost_retained, cost_a_only, cost_q_only, cost_a, cost_q):
    total_union = a_eligible + q_eligible - both
    pa = safe_div(disagreement, n)
    row_sums = {}
    col_sums = {}
    for (i, j), v in matrix.items():
        row_sums[i] = row_sums.get(i, 0) + v
        col_sums[j] = col_sums.get(j, 0) + v
    chance = safe_div(sum(row_sums.get(k, 0) * col_sums.get(k, 0)
                          for k in set(row_sums) | set(col_sums)), n*n)
    kappa = (1-pa-chance)/(1-chance) if n and np.isfinite(chance) and chance < 1 else np.nan
    return dict(
        joint_common_pixels=n, joint_common_ha=area(n),
        joint_disagreement_pixels=disagreement,
        joint_disagreement_pct=100*pa if np.isfinite(pa) else np.nan,
        joint_agreement_pct=100*(1-pa) if np.isfinite(pa) else np.nan,
        joint_cohens_kappa=kappa,
        annual_eligible_ha=area(a_eligible), quarter_eligible_ha=area(q_eligible),
        retained_eligible_ha=area(both), annual_only_ha=area(only_a),
        quarter_only_ha=area(only_q), gross_displacement_ha=area(only_a+only_q),
        net_eligible_change_ha=area(only_q-only_a),
        eligible_jaccard=safe_div(both, total_union),
        annual_cost_usd=cost_a, quarter_cost_usd=cost_q,
        retained_cost_usd=cost_retained, annual_only_cost_usd=cost_a_only,
        quarter_only_cost_usd=cost_q_only,
        gross_cost_displacement_usd=cost_a_only+cost_q_only,
        net_cost_change_usd=cost_q-cost_a,
        annual_cost_retention_pct=100*safe_div(cost_retained, cost_a),
        cost_weighted_jaccard=safe_div(cost_retained, cost_retained+cost_a_only+cost_q_only),
    )


def run_case(country, season, quarter, pheno_name):
    print(f'\n=== {country} {quarter} ===', flush=True)
    pheno_path = PHENO_ROOT / pheno_name
    ja_path = JOINT_DIR / 'JointSTP_Annual_EA250m.tif'
    jq_path = JOINT_DIR / f'JointSTP_{season}_EA250m.tif'
    ea_path = ECON_DIR / '08_eligible_STP_Annual_Pmin1.tif'
    eq_path = ECON_DIR / f'08_eligible_STP_{season}_Pmin1.tif'
    cid_path = ECON_DIR / '08_country_id_EA250m.tif'
    required = [pheno_path, ja_path, jq_path, cid_path]
    if RUN_ECONOMIC:
        required += [ea_path, eq_path]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(f'Missing input: {p}')

    with ExitStack() as stack:
        ja = stack.enter_context(rasterio.open(ja_path))
        jq = stack.enter_context(rasterio.open(jq_path))
        cid = stack.enter_context(rasterio.open(cid_path))
        ph = stack.enter_context(rasterio.open(pheno_path))
        check_grid(ja, jq, 'JointSTP quarter')
        check_grid(ja, cid, 'country IDs')
        if ph.count < 3:
            raise ValueError(f'{pheno_name}: expected >=3 bands (aligned, sufficient_data, valid_years).')
        if RUN_ECONOMIC:
            ea = stack.enter_context(rasterio.open(ea_path))
            eq = stack.enter_context(rasterio.open(eq_path))
            check_grid(ja, ea, 'Annual economic eligibility')
            check_grid(ja, eq, 'Quarter economic eligibility')
        else:
            ea = eq = None

        if ja.crs is None or ph.crs is None:
            raise ValueError('A raster has no CRS.')
        if not ja.crs.is_projected or not np.isclose(abs(ja.transform.a*ja.transform.e-ja.transform.b*ja.transform.d)/10000, PIXEL_AREA_HA, atol=0.001):
            raise ValueError('Expected a projected 250 m grid with 6.25 ha pixels.')
        bounds = transform_bounds(ph.crs, ja.crs, *ph.bounds, densify_pts=21)
        win = from_bounds(*bounds, transform=ja.transform)
        c0 = max(0, math.floor(win.col_off)-2)
        r0 = max(0, math.floor(win.row_off)-2)
        c1 = min(ja.width, math.ceil(win.col_off+win.width)+2)
        r1 = min(ja.height, math.ceil(win.row_off+win.height)+2)
        if c0 >= c1 or r0 >= r1:
            raise ValueError(f'{country}: MODIS mask does not overlap STP grid.')

        # Nearest-neighbour, categorical, band-preserving MODIS -> EA250m warp.
        # IMPORTANT: zero is a meaningful MODIS value; do not set src_nodata=0.
        vrt = stack.enter_context(WarpedVRT(
            ph, crs=ja.crs, transform=ja.transform,
            width=ja.width, height=ja.height,
            resampling=Resampling.nearest, nodata=255,
            src_nodata=ph.nodata if ph.nodata not in (None, 0) else None,
        ))

        # Identify country ID from the dominant positive ID under the exported
        # mask footprint; then exclude any boundary spillover consistently.
        preliminary_ids = {}
        for rr in range(r0, r1, BLOCK):
            for cc in range(c0, c1, BLOCK):
                ww = Window(cc, rr, min(BLOCK, c1-cc), min(BLOCK, r1-rr))
                iid = cid.read(1, window=ww)
                pp = vrt.read(1, window=ww)
                foot = vrt.dataset_mask(window=ww) > 0
                ok = foot & (iid > 0) & (pp != 255)
                if np.any(ok):
                    vals, nums = np.unique(iid[ok], return_counts=True)
                    for value, count in zip(vals, nums):
                        preliminary_ids[int(value)] = preliminary_ids.get(int(value), 0) + int(count)
        if not preliminary_ids:
            raise RuntimeError(f'{country}: no country-ID pixels under MODIS footprint')
        id_main = max(preliminary_ids, key=preliminary_ids.get)

        domains = ['full', 'aligned', 'nonaligned']
        totals = {d: dict(n=0, disagree=0, a=0, q=0, both=0, only_a=0,
                          only_q=0, retained_cost=0., a_only_cost=0.,
                          q_only_cost=0., cost_a=0., cost_q=0., matrix={}) for d in domains}
        coverage = dict(country_id_pixels=0, modis_sufficient_pixels=0,
                        modis_aligned_pixels=0, modis_nonaligned_pixels=0,
                        modis_insufficient_pixels=0, joint_common_pixels=0,
                        joint_common_aligned_pixels=0,
                        joint_common_nonaligned_pixels=0,
                        joint_common_insufficient_pixels=0)
        annual_codes, quarter_codes = set(), set()
        country_ids = {}
        inconsistent = 0

        for row in range(r0, r1, BLOCK):
            for col in range(c0, c1, BLOCK):
                w = Window(col, row, min(BLOCK, c1-col), min(BLOCK, r1-row))
                ids = cid.read(1, window=w)
                # Outside-country pixels of the rectangular bounding box are
                # excluded by MODIS source coverage, which is clipped to country.
                pharr = vrt.read([1, 2, 3], window=w)
                source_footprint = vrt.dataset_mask(window=w) > 0
                in_country = source_footprint & (ids == id_main) & (pharr[0] != 255)
                if not np.any(in_country):
                    continue
                uniq, counts = np.unique(ids[in_country], return_counts=True)
                for u, cnt in zip(uniq, counts):
                    country_ids[int(u)] = country_ids.get(int(u), 0) + int(cnt)
                # Expect a single country ID, except near rasterized boundaries.
                sufficient = in_country & (pharr[1] == 1)
                aligned = sufficient & (pharr[0] == 1)
                nonaligned = sufficient & (pharr[0] == 0)
                insufficient = in_country & (pharr[1] == 0)
                inconsistent += int(np.count_nonzero(in_country & (pharr[0] == 1) & (pharr[1] != 1)))
                coverage['country_id_pixels'] += int(in_country.sum())
                coverage['modis_sufficient_pixels'] += int(sufficient.sum())
                coverage['modis_aligned_pixels'] += int(aligned.sum())
                coverage['modis_nonaligned_pixels'] += int(nonaligned.sum())
                coverage['modis_insufficient_pixels'] += int(insufficient.sum())

                a = ja.read(1, window=w)
                q = jq.read(1, window=w)
                joint = valid_joint(a, ja.nodata, in_country) & valid_joint(q, jq.nodata, in_country)
                coverage['joint_common_pixels'] += int(joint.sum())
                coverage['joint_common_aligned_pixels'] += int((joint & aligned).sum())
                coverage['joint_common_nonaligned_pixels'] += int((joint & nonaligned).sum())
                coverage['joint_common_insufficient_pixels'] += int((joint & insufficient).sum())
                if RUN_ECONOMIC:
                    eav = ea.read(1, window=w)
                    eqv = eq.read(1, window=w)
                    # Preserve 0 as a valid NON-eligible code; do not treat it as
                    # missing. Joint common support defines assessment validity.
                    if np.any(joint & ~np.isin(eav, (0,)+ELIGIBLE_CODES)) or np.any(joint & ~np.isin(eqv, (0,)+ELIGIBLE_CODES)):
                        raise ValueError(f'{country}: unexpected economic raster codes. Inspect Pmin1 raster.')
                for d, spatial in [('full', in_country), ('aligned', aligned), ('nonaligned', nonaligned)]:
                    use = joint & spatial
                    if not np.any(use):
                        continue
                    t = totals[d]
                    av, qv = a[use].astype(np.int32), q[use].astype(np.int32)
                    annual_codes.update(np.unique(av).tolist())
                    quarter_codes.update(np.unique(qv).tolist())
                    t['n'] += len(av)
                    t['disagree'] += int(np.count_nonzero(av != qv))
                    pair, num = np.unique(np.stack((av, qv), axis=1), axis=0, return_counts=True)
                    for (aa, qq), cnt in zip(pair, num):
                        key = (int(aa), int(qq))
                        t['matrix'][key] = t['matrix'].get(key, 0) + int(cnt)
                    if RUN_ECONOMIC:
                        e1, e2 = eav[use], eqv[use]
                        aok = np.isin(e1, ELIGIBLE_CODES)
                        qok = np.isin(e2, ELIGIBLE_CODES)
                        both = aok & qok
                        onlya = aok & ~qok
                        onlyq = qok & ~aok
                        t['a'] += int(aok.sum())
                        t['q'] += int(qok.sum())
                        t['both'] += int(both.sum())
                        t['only_a'] += int(onlya.sum())
                        t['only_q'] += int(onlyq.sum())
                        # Each window's eligible class determines its own cost.
                        for code, unit in COST_USD_HA.items():
                            ca = float(np.count_nonzero(aok & (e1 == code))) * PIXEL_AREA_HA * unit
                            cq = float(np.count_nonzero(qok & (e2 == code))) * PIXEL_AREA_HA * unit
                            t['cost_a'] += ca
                            t['cost_q'] += cq
                            t['retained_cost'] += float(np.count_nonzero(both & (e1 == code))) * PIXEL_AREA_HA * unit
                            t['a_only_cost'] += float(np.count_nonzero(onlya & (e1 == code))) * PIXEL_AREA_HA * unit
                            t['q_only_cost'] += float(np.count_nonzero(onlyq & (e2 == code))) * PIXEL_AREA_HA * unit

        # The dominant country ID was fixed before the comparisons.
        if inconsistent:
            raise RuntimeError(f'{country}: {inconsistent} aligned pixels lack sufficient_data=1.')
        if not totals['aligned']['n']:
            warnings.warn(f'{country}: zero aligned pixels on valid JointSTP support.')

        result_rows = []
        transitions = []
        for d, t in totals.items():
            metrics = summary_from_counts(t['n'], t['disagree'], t['matrix'],
                                          t['a'], t['q'], t['both'], t['only_a'], t['only_q'],
                                          t['retained_cost'], t['a_only_cost'], t['q_only_cost'],
                                          t['cost_a'], t['cost_q'])
            result_rows.append(dict(country=country, quarter=quarter, season=season,
                                    domain=d, country_id=id_main, **metrics))
            for (a_code, q_code), count in sorted(t['matrix'].items()):
                transitions.append(dict(country=country, quarter=quarter, domain=d,
                                        annual_code=a_code, quarter_code=q_code,
                                        pixels=count, area_ha=area(count),
                                        share_of_domain_pct=100*safe_div(count, t['n'])))
        coverage_row = dict(country=country, quarter=quarter, country_id=id_main,
                            modis_file=pheno_name, **coverage)
        for key in list(coverage):
            coverage_row[key.replace('_pixels', '_ha')] = area(coverage[key])
        coverage_row['aligned_share_of_sufficient_pct'] = 100*safe_div(
            coverage['modis_aligned_pixels'], coverage['modis_sufficient_pixels'])
        coverage_row['joint_common_share_of_modis_aligned_pct'] = 100*safe_div(
            coverage['joint_common_aligned_pixels'], coverage['modis_aligned_pixels'])
        audit = dict(country=country, quarter=quarter,
                     joint_annual_codes=sorted(annual_codes), joint_quarter_codes=sorted(quarter_codes),
                     joint_annual_nodata=ja.nodata, joint_quarter_nodata=jq.nodata,
                     joint_zero_excluded=JOINT_ZERO_IS_NODATA,
                     stp_crs=str(ja.crs), stp_resolution=ja.res,
                     modis_crs=str(ph.crs), modis_resolution=ph.res,
                     country_id_histogram=country_ids,
                     modis_band_descriptions=ph.descriptions,
                     pixel_area_ha_assumed=PIXEL_AREA_HA)
        print(f"  Country ID: {id_main} | aligned common pixels: {totals['aligned']['n']:,}")
        print(f"  Joint STP annual codes: {sorted(annual_codes)}")
        print(f"  Joint STP quarter codes: {sorted(quarter_codes)}")
        for rr in result_rows:
            print(f"  {rr['domain']:10s} disagreement={rr['joint_disagreement_pct']:.2f}% "
                  f"Jaccard={rr['eligible_jaccard']:.3f}")
        return coverage_row, result_rows, transitions, audit


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    coverage_rows, metrics_rows, transition_rows, audits = [], [], [], []
    for case in CASES:
        cov, metrics, transitions, audit = run_case(*case)
        coverage_rows.append(cov)
        metrics_rows.extend(metrics)
        transition_rows.extend(transitions)
        audits.append(audit)
    pd.DataFrame(coverage_rows).to_csv(OUTPUT/'15_phenology_coverage.csv', index=False)
    df = pd.DataFrame(metrics_rows)
    df.to_csv(OUTPUT/'15_joint_STP_and_economic_robustness.csv', index=False)
    pd.DataFrame(transition_rows).to_csv(OUTPUT/'15_joint_STP_transitions.csv', index=False)
    with (OUTPUT/'15_input_and_code_audit.json').open('w', encoding='utf-8') as f:
        json.dump(audits, f, indent=2, default=str)
    pivot = df.pivot(index=['country','quarter'], columns='domain', values='joint_disagreement_pct')
    pivot['aligned_minus_full_pp'] = pivot['aligned'] - pivot['full']
    pivot['aligned_minus_nonaligned_pp'] = pivot['aligned'] - pivot['nonaligned']
    pivot.reset_index().to_csv(OUTPUT/'15_phenology_contrast_summary.csv', index=False)
    print('\nCOMPLETE. Outputs:', OUTPUT)
    print(pivot.round(2).to_string())
    print('\nCAUTION: JointSTP codes are nominal. No ecological diagnosis is inferred from these codes.')

if __name__ == '__main__':
    main()

# %%
