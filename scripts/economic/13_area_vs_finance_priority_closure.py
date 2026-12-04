#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 13 — Country-level area-vs-finance priority closure, State3yr.

Reads the already validated Stage-12 national portfolio table. No rasters are
changed or reprocessed. Uses the SAME vegetated-area denominators and the
SAME cost and spatial eligibility rules as the earlier financial workflow.

IMPORTANT: Stage 12 ranks finance pressure with 'min' ties. Preserve its
financial priority ranks for exact consistency with existing manuscript
statistics; do not force ordinal ranks on tied values.

Outputs support Chapter-D Figures D17 and D18.
"""
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_OUTPUT_ROOT = Path(
    workspace_path('analysis')
)
TOP_K = (5, 10, 15)


def parse_args():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--output-root', default=str(DEFAULT_OUTPUT_ROOT))
    args, extra = p.parse_known_args()
    if extra:
        print('[info] Ignoring environment arguments:', extra)
    return args


def check_columns(df, cols):
    missing = sorted(set(cols).difference(df.columns))
    if missing:
        raise KeyError(f'Stage-12 country ranking missing columns: {missing}\nAvailable: {list(df.columns)}')


def ranks_desc(series):
    # Tie semantics match Stage 12.
    return pd.to_numeric(series, errors='raise').rank(ascending=False, method='min').astype('int64')


def corr_rank(x, y):
    x = pd.Series(x, dtype=float)
    y = pd.Series(y, dtype=float)
    if len(x) < 3 or x.std(ddof=0) == 0 or y.std(ddof=0) == 0:
        return np.nan
    return float(x.corr(y))


def build_closure(df):
    required = [
        'country', 'national_vegetated_domain_ha',
        'annual_eligible_area_ha', 'persistent_q4_area_ha',
        'annual_eligible_share_of_vegetated_pct',
        'persistent_eligible_share_of_vegetated_pct',
        'annual_investment_pressure_usd_per_veg_ha',
        'persistent_investment_pressure_usd_per_veg_ha',
        'annual_prospective_cost_usd', 'persistent_prospective_cost_usd',
        'annual_priority_rank', 'persistent_priority_rank',
    ]
    check_columns(df, required)
    df = df.copy()
    if df.country.isna().any() or df.country.astype(str).duplicated().any():
        raise ValueError('Country names must be unique and non-missing in Stage 12')
    df = df.loc[pd.to_numeric(df.national_vegetated_domain_ha, errors='raise') > 0].copy()
    if df.empty:
        raise ValueError('No valid national vegetated-area denominators')
    for c in required:
        if c == 'country':
            continue
        df[c] = pd.to_numeric(df[c], errors='raise')
    for x in ['annual', 'persistent']:
        area_share = f'{x}_eligible_share_of_vegetated_pct'
        finance_pressure = f'{x}_investment_pressure_usd_per_veg_ha'
        area_rank = f'{x}_area_priority_rank'
        finance_rank = f'{x}_finance_priority_rank_closure'
        shift_col = f'{x}_area_to_finance_rank_shift'
        df[area_rank] = ranks_desc(df[area_share])
        # Retain Stage-12's finance rank, avoiding drift between analyses.
        df[finance_rank] = df[f'{x}_priority_rank'].astype('int64')
        df[shift_col] = df[finance_rank] - df[area_rank]
        df[f'{x}_abs_area_to_finance_rank_shift'] = df[shift_col].abs()
        # Recalculate the reference rank only for QA of Stage-12 consistency.
        check = ranks_desc(df[finance_pressure])
        if not np.array_equal(check.to_numpy(), df[finance_rank].to_numpy()):
            raise RuntimeError(f'Stage 12 {x} finance rank disagrees with underlying pressure')
    df['annual_to_persistent_finance_rank_shift'] = (
        df.persistent_finance_priority_rank_closure - df.annual_finance_priority_rank_closure
    )
    df['annual_to_persistent_finance_rank_shift_abs'] = (
        df.annual_to_persistent_finance_rank_shift.abs()
    )
    # Cross-check financial / area denominator identities, with rounding margin.
    for x in ['annual', 'persistent']:
        area_col = 'annual_eligible_area_ha' if x == 'annual' else 'persistent_q4_area_ha'
        cost_col = f'{x}_prospective_cost_usd'
        pct_col = f'{x}_eligible_share_of_vegetated_pct'
        pressure_col = f'{x}_investment_pressure_usd_per_veg_ha'
        reconstructed_area_pct = 100 * df[area_col] / df.national_vegetated_domain_ha
        reconstructed_pressure = df[cost_col] / df.national_vegetated_domain_ha
        if not np.allclose(reconstructed_area_pct, df[pct_col], atol=1e-7, rtol=1e-8):
            raise RuntimeError(f'Stage 12 {x} area share fails denominator identity')
        if not np.allclose(reconstructed_pressure, df[pressure_col], atol=1e-7, rtol=1e-8):
            raise RuntimeError(f'Stage 12 {x} finance pressure fails denominator identity')
    return df.sort_values(['annual_finance_priority_rank_closure', 'country']).reset_index(drop=True)


def summary_tables(df):
    rows = []
    topk = []
    for name in ('annual', 'persistent'):
        ra = df[f'{name}_area_priority_rank']
        rf = df[f'{name}_finance_priority_rank_closure']
        delta = df[f'{name}_area_to_finance_rank_shift']
        rows.append({
            'comparison': f'{name}_area_vs_finance',
            'n_countries': len(df),
            'spearman_rho': corr_rank(ra, rf),
            'median_absolute_rank_shift': float(delta.abs().median()),
            'mean_absolute_rank_shift': float(delta.abs().mean()),
            'n_abs_shift_gt_5': int((delta.abs() > 5).sum()),
            'max_absolute_rank_shift': int(delta.abs().max()),
        })
        for k in TOP_K:
            k0 = min(k, len(df))
            # All countries at a tied top-K threshold can be included; record
            # realised set sizes rather than implicitly assuming exactly K.
            sa = set(df.loc[ra <= k0, 'country'])
            sf = set(df.loc[rf <= k0, 'country'])
            inter = sa & sf
            topk.append({
                'comparison': f'{name}_area_vs_finance', 'top_k': k0,
                'n_area_top_k': len(sa), 'n_finance_top_k': len(sf),
                'n_overlap': len(inter),
                'overlap_pct_of_top_k': 100 * len(inter) / k0 if k0 else np.nan,
                'jaccard_top_k': len(inter) / len(sa | sf) if sa | sf else np.nan,
                'overlap_countries': '; '.join(sorted(inter)),
            })
    delta = df.annual_to_persistent_finance_rank_shift
    rows.append({
        'comparison': 'annual_vs_persistent_finance',
        'n_countries': len(df),
        'spearman_rho': corr_rank(df.annual_finance_priority_rank_closure, df.persistent_finance_priority_rank_closure),
        'median_absolute_rank_shift': float(delta.abs().median()),
        'mean_absolute_rank_shift': float(delta.abs().mean()),
        'n_abs_shift_gt_5': int((delta.abs() > 5).sum()),
        'max_absolute_rank_shift': int(delta.abs().max()),
    })
    return pd.DataFrame(rows), pd.DataFrame(topk)


def main():
    ts = time.perf_counter()
    args = parse_args()
    out = Path(args.output_root) / 'outputs' / 'economic'
    src = out / '12_country_priority_ranking.csv'
    if not src.exists():
        raise FileNotFoundError(f'Stage 12 must finish before Stage 13:\n{src}')
    raw = pd.read_csv(src)
    result = build_closure(raw)
    summary, topk = summary_tables(result)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        'ranking': out / '13_area_vs_finance_country_ranking.csv',
        'topk': out / '13_area_vs_finance_topk_overlap.csv',
        'summary': out / '13_area_vs_finance_priority_summary.csv',
        'metadata': out / '13_area_vs_finance_run_metadata.json',
    }
    result.to_csv(paths['ranking'], index=False)
    topk.to_csv(paths['topk'], index=False)
    summary.to_csv(paths['summary'], index=False)
    paths['metadata'].write_text(json.dumps({
        'timestamp': datetime.now().isoformat(),
        'source': str(src), 'n_countries': len(result),
        'time_seconds': round(time.perf_counter() - ts, 3),
        'state_definition': '3/3 Persistent Poor recent; baseline recovery separate',
        'finance': 'Stage-12 cost and denominator definitions unchanged',
    }, indent=2), encoding='utf-8')
    print('\nSTAGE 13 — AREA VS FINANCE CLOSURE: PASS')
    print(summary.to_string(index=False))
    for name, p in paths.items():
        print(f'[write] {name}: {p}')
    print(f'Runtime: {time.perf_counter() - ts:.2f} seconds')


if __name__ == '__main__':
    main()
