#!/usr/bin/env python3
"""Exact block-wise audit of historical-State domain restrictions.

Compares the joint mask against (a) the recent-only joint domain and (b) an optional external comparison mask. All counts
are actual pixel intersections, NOT guesses based on chart labels.

An optional comparison mask that is not available is reported as missing without failing.
No ecological diagnosis, LULC selection, or portfolio calculation is changed.
"""
from __future__ import annotations
from src.release_paths import workspace_path, repository_path
from contextlib import ExitStack
from pathlib import Path
import csv, json, argparse, time
import numpy as np
import rasterio

PROJECT = Path(workspace_path(''))
NEW_ROOT = PROJECT / 'analysis'
OLD_DOMAIN = PROJECT / 'comparison_domain' / '01_common_domain_joint_EA250m.tif'
NEW = NEW_ROOT / 'outputs' / 'common_domains'
CONTEXT = PROJECT / 'Produc_metrics' / 'MajorLULC'
NAMES = {
    'recent_state': NEW / '01_common_domain_state_EA250m.tif',
    'baseline_state': NEW / '01_common_domain_state_baseline_EA250m.tif',
    'trend': NEW / '01_common_domain_trend_EA250m.tif',
    'performance': NEW / '01_common_domain_performance_EA250m.tif',
    'joint': NEW / '01_common_domain_joint_EA250m.tif',
    'lulc': CONTEXT / 'LULC_major_reporting_2022_EA250m.tif',
    'country': CONTEXT / 'Country_ID_EA250m.tif',
    'ecoregion': CONTEXT / 'Ecoregion_ID_EA250m.tif',
}

def analyze(new_root=NEW_ROOT, old_domain=OLD_DOMAIN, paths=None):
    start=time.perf_counter()
    out=Path(new_root)/'outputs'/'diagnostics'
    out.mkdir(parents=True,exist_ok=True)
    paths=dict(paths) if paths is not None else {**NAMES}
    old_domain=Path(old_domain)
    old_available=old_domain.is_file()
    if old_available:
        paths['comparison_joint']=old_domain
    for name,p in paths.items():
        if not Path(p).is_file():
            raise FileNotFoundError(f'Input absent for domain attribution: {name}: {p}')
    keys=['new_joint','recent_only','baseline_excluded_from_recent','old_joint',
          'old_and_new','old_only','new_only','recent_only_not_in_old',
          'old_only_baseline_invalid','old_only_recent_invalid',
          'old_only_trend_invalid','old_only_performance_invalid',
          'old_only_context_invalid']
    counts={key:0 for key in keys}
    with ExitStack() as stack:
        src={key:stack.enter_context(rasterio.open(p)) for key,p in paths.items()}
        ref=src['joint']
        for key,ds in src.items():
            if (ref.width,ref.height,ref.crs,ref.transform)!=(ds.width,ds.height,ds.crs,ds.transform):
                raise ValueError(f'Grid mismatch: {key} vs new joint raster')
        px_ha=abs(ref.transform.a*ref.transform.e - ref.transform.b*ref.transform.d)/10000
        total=0
        for i,(_,window) in enumerate(ref.block_windows(1),1):
            r={key:ds.read(1,window=window) for key,ds in src.items()}
            state=r['recent_state']==1
            hist=r['baseline_state']==1
            trend=r['trend']==1
            perf=r['performance']==1
            ctx=np.isin(r['lulc'],range(1,12)) & (r['country']>0) & (r['ecoregion']>0)
            recent=state&trend&perf&ctx
            current=r['joint']==1
            if not np.array_equal(current,recent&hist):
                raise AssertionError('New joint mask does not equal recent-only intersection with baseline')
            counts['new_joint']+=int(current.sum())
            counts['recent_only']+=int(recent.sum())
            counts['baseline_excluded_from_recent']+=int((recent & ~hist).sum())
            if old_available:
                old=r['comparison_joint']==1
                lost=old & ~current
                counts['old_joint']+=int(old.sum())
                counts['old_and_new']+=int((old&current).sum())
                counts['old_only']+=int(lost.sum())
                counts['new_only']+=int((current&~old).sum())
                counts['recent_only_not_in_old']+=int((recent&~old).sum())
                counts['old_only_baseline_invalid']+=int((lost&~hist).sum())
                counts['old_only_recent_invalid']+=int((lost&~state).sum())
                counts['old_only_trend_invalid']+=int((lost&~trend).sum())
                counts['old_only_performance_invalid']+=int((lost&~perf).sum())
                counts['old_only_context_invalid']+=int((lost&~ctx).sum())
            total+=current.size
            if i%500==0:
                print(f'[domain audit] {i:,} blocks scanned in {time.perf_counter()-start:.1f}s',flush=True)
    if counts['baseline_excluded_from_recent']!=counts['recent_only']-counts['new_joint']:
        raise AssertionError('Historical-baseline attribution identity failed')
    if old_available:
        if counts['old_only']-counts['new_only']!=counts['old_joint']-counts['new_joint']:
            raise AssertionError('Comparison vs joint mask decomposition identity failed')
    rows=[{'measure':key,'pixels':v,'area_ha':v*px_ha,'area_mha':v*px_ha/1e6,
           'interpretation':('Non-exclusive cause; may overlap other causes' if key.startswith('old_only_') and key not in ('old_only',) else '')}
          for key,v in counts.items() if old_available or not key.startswith(('old','recent_only_not_in_old'))]
    csvpath=out/'01a_domain_change_audit.csv'
    with csvpath.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
    md={
        'new_joint_mha':counts['new_joint']*px_ha/1e6,
        'recent_only_joint_mha':counts['recent_only']*px_ha/1e6,
        'baseline_exclusion_mha':counts['baseline_excluded_from_recent']*px_ha/1e6,
        'comparison_mask_available':old_available,
        'comparison_joint_mha': counts['old_joint']*px_ha/1e6 if old_available else None,
        'difference_old_minus_new_mha':(counts['old_joint']-counts['new_joint'])*px_ha/1e6 if old_available else None,
        'notes':'Cause indicators for losses are NOT additive: validity exclusions may overlap.',
        'source_original_mask':str(old_domain), 'elapsed_seconds':round(time.perf_counter()-start,2)}
    (out/'01a_domain_change_audit.json').write_text(json.dumps(md,indent=2),encoding='utf8')
    print(json.dumps(md,indent=2))
    print('[write]',csvpath)
    return md

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--new-root',default=str(NEW_ROOT));p.add_argument('--old-domain',default=str(OLD_DOMAIN));a=p.parse_args()
    analyze(a.new_root,a.old_domain)
