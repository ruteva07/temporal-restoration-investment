#!/usr/bin/env python3
"""Q04 add-on: country Top-N reproducibility using NEW 3-year State portfolios.

Inputs produced by stages 09 and 12; does NOT attempt to read a wide
country-priority table as if it were country-by-quarter long form.
Ranks are by prospective cost per national VEGETATED hectare (investment
pressure), consistent with the paper; not actual access to restoration finance.
"""
from __future__ import annotations
from src.release_paths import workspace_path, repository_path
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(workspace_path('analysis'))
ECON = ROOT / 'outputs' / 'economic'
OUT_DIR = ECON / 'COUNTRY_TEMPORAL_PRIORITY_3YR_STATE'
WINDOWS = ['Annual','Jan_Mar','Apr_Jun','Jul_Sep','Oct_Dec']
QUARTERS = WINDOWS[1:]
LABEL = {'Annual':'Annual','Jan_Mar':'Jan–Mar','Apr_Jun':'Apr–Jun','Jul_Sep':'Jul–Sep','Oct_Dec':'Oct–Dec'}
TOP_N_VALUES = [5, 10, 15]
AREA_BASIS = 'share'       # comparable cross-country area: eligible area / national vegetated area
FINANCE_BASIS = 'pressure' # comparable cross-country finance: USD / national vegetated hectare


def require(path, cols):
    if not path.exists(): raise FileNotFoundError(f'Missing stage output: {path}. Complete stages 09 and 12 first.')
    df = pd.read_csv(path)
    absent = set(cols).difference(df)
    if absent: raise ValueError(f'{path.name} missing columns {sorted(absent)}; got {list(df.columns)}')
    return df


def create_long():
    annual = require(ECON / '12_country_priority_ranking.csv', [
        'country_id','country','national_vegetated_domain_ha','annual_eligible_area_ha',
        'annual_prospective_cost_usd','annual_investment_pressure_usd_per_veg_ha'])
    raw = require(ECON / '09_primary_country_portfolio.csv', [
        'window','country_id','area_ha','prospective_project_cost_2024_usd'])
    if annual.country_id.duplicated().any(): raise ValueError('Duplicate countries in stage 12 ranking')
    if annual['national_vegetated_domain_ha'].le(0).any():
        raise ValueError('Invalid vegetated-area denominator in stage 12 ranking')
    if not set(raw.window.unique()).issubset(WINDOWS):
        raise ValueError(f'Unexpected temporal windows in 09: {set(raw.window.unique())-set(WINDOWS)}')
    if not set(raw.country_id.unique()).issubset(set(annual.country_id)):
        raise ValueError('Stage 09 contains country IDs absent from stage 12 country registry')
    raw['area_ha'] = pd.to_numeric(raw['area_ha'],errors='raise')
    raw['prospective_project_cost_2024_usd'] = pd.to_numeric(raw['prospective_project_cost_2024_usd'],errors='raise')
    if (raw[['area_ha','prospective_project_cost_2024_usd']] < 0).any().any():
        raise ValueError('Negative area/cost in country portfolio')
    aggregated=(raw.groupby(['country_id','window'],as_index=False)[['area_ha','prospective_project_cost_2024_usd']]
                .sum())
    grid = (pd.MultiIndex.from_product([annual.country_id, WINDOWS],names=['country_id','window'])
            .to_frame(index=False))
    df=(grid.merge(annual[['country_id','country','national_vegetated_domain_ha']],on='country_id',how='left',validate='many_to_one')
        .merge(aggregated,on=['country_id','window'],how='left',validate='one_to_one'))
    df[['area_ha','prospective_project_cost_2024_usd']]=df[['area_ha','prospective_project_cost_2024_usd']].fillna(0)
    df['area_share_pct']=100 * df.area_ha/df.national_vegetated_domain_ha
    df['investment_pressure_usd_per_veg_ha']=df.prospective_project_cost_2024_usd/df.national_vegetated_domain_ha
    # Fail if this input is not the corresponding recalculated 3-year State portfolio.
    aa=df.loc[df.window=='Annual'].merge(annual[['country_id','annual_eligible_area_ha','annual_prospective_cost_usd']],on='country_id')
    for x,y in [('area_ha','annual_eligible_area_ha'),('prospective_project_cost_2024_usd','annual_prospective_cost_usd')]:
        if not np.allclose(aa[x],aa[y],rtol=1e-6,atol=1):
            bad=aa.loc[~np.isclose(aa[x],aa[y],rtol=1e-6,atol=1),['country',x,y]]
            raise ValueError('Stage 09 Annual amounts disagree with Stage 12: '+bad.head(5).to_string(index=False))
    if len(df)!=len(annual)*5: raise AssertionError('Country × representation grid is incomplete')
    a_col='area_share_pct' if AREA_BASIS=='share' else 'area_ha'
    c_col='investment_pressure_usd_per_veg_ha' if FINANCE_BASIS=='pressure' else 'prospective_project_cost_2024_usd'
    df['area_rank']=np.nan; df['finance_rank']=np.nan
    # deterministic tie break by country name: exactly N selected at each Top-N threshold
    for w in WINDOWS:
        selector=df.window==w
        for metric,rank in [(a_col,'area_rank'),(c_col,'finance_rank')]:
            sub=df.loc[selector,['country_id','country',metric]].sort_values([metric,'country'],ascending=[False,True])
            df.loc[sub.index,rank]=np.arange(1,len(sub)+1)
    df[['area_rank','finance_rank']]=df[['area_rank','finance_rank']].astype(int)
    return df.sort_values(['window','finance_rank']),len(annual)


def analyze_topn(df, n):
    annual=df[df.window=='Annual'].set_index('country_id')
    annual_top=set(annual.loc[annual.finance_rank<=n].index)
    data=[]; pairwise=[]
    for w in QUARTERS:
        q=df[df.window==w].set_index('country_id')
        pairwise.append({'top_n':n,'quarter':w,'overlap_n':len(annual_top & set(q.loc[q.finance_rank<=n].index)),
                        'overlap_pct':100*len(annual_top & set(q.loc[q.finance_rank<=n].index))/n,
                        'spearman_finance_rank':annual.finance_rank.corr(q.finance_rank,method='spearman'),
                        'median_abs_rank_shift':(q.finance_rank-annual.finance_rank).abs().median()})
    for cid in annual_top:
        x=annual.loc[cid]; item={'top_n':n,'country_id':cid,'country':x.country,'annual_finance_rank':int(x.finance_rank)}
        found=0
        for w in QUARTERS:
            q=df[(df.window==w)&(df.country_id==cid)].iloc[0]
            item[f'{w}_rank']=int(q.finance_rank)
            item[f'{w}_in_topN']=int(q.finance_rank<=n)
            found+=item[f'{w}_in_topN']
        item['quarterly_reproduction_count']=found
        data.append(item)
    detail=pd.DataFrame(data).sort_values('annual_finance_rank')
    summary=pd.DataFrame([{'top_n':n,'quarters_reproducing_annual_topN':j,
                           'n_countries':int((detail.quarterly_reproduction_count==j).sum()),
                           'pct_of_annual_topN':100*(detail.quarterly_reproduction_count==j).mean()}
                          for j in range(5)])
    # Outside Annual, included in multiple quarter TopN groups
    outside=[]
    for cid, block in df[df.window!='Annual'].groupby('country_id'):
        if cid in annual_top: continue
        hits=int((block.finance_rank<=n).sum())
        if hits: outside.append({'top_n':n,'country':block.iloc[0].country,'country_id':cid,
                                 'quarters_in_topN':hits})
    return detail,summary,pd.DataFrame(pairwise),pd.DataFrame(outside)


def figure(detail, summary, n):
    col=['Annual']+QUARTERS
    fig,ax=plt.subplots(figsize=(9,max(4.8,0.52*n+2)))
    arr=np.array([[int(row['annual_finance_rank'])<=n]+[int(row[f'{w}_in_topN'])==1 for w in QUARTERS]
                  for _,row in detail.iterrows()],dtype=int)
    ax.imshow(arr,aspect='auto',cmap='cividis',vmin=0,vmax=1)
    ax.set_xticks(range(5),[LABEL[w] for w in col])
    ax.set_yticks(range(len(detail)),detail.country)
    for i,(_,row) in enumerate(detail.iterrows()):
        for j,w in enumerate(col):
            val=int(row['annual_finance_rank'] if w=='Annual' else row[f'{w}_rank'])
            ax.text(j,i,str(val),ha='center',va='center',color='white' if arr[i,j]==0 else 'black',fontsize=9)
        ax.text(4.65,i,f"{int(row['quarterly_reproduction_count'])}/4",va='center',fontsize=9)
    ax.set_xlim(-.5,5.3);ax.set_title(f'Annual Top-{n} investment-pressure priorities: quarterly reproducibility')
    ax.set_xlabel('Cell = national ranking; right = number of quarterly Top-N appearances')
    fig.tight_layout()
    fig.savefig(OUT_DIR/f'Figure_country_Top{n}_temporal_persistence_matrix.png',dpi=250,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.8,4.4))
    ax.bar(summary.quarters_reproducing_annual_topN,summary.n_countries)
    ax.set_xticks(range(5),[f'{q}/4' for q in range(5)]);ax.set_ylabel('Annual Top-N countries')
    ax.set_title(f'Annual Top-{n} countries appearing in quarterly Top-{n} lists')
    for _,r in summary.iterrows():ax.text(r.quarters_reproducing_annual_topN,r.n_countries+.03,f"{int(r.n_countries)}",ha='center')
    ax.set_ylim(0,max(1,summary.n_countries.max()*1.2));fig.tight_layout()
    fig.savefig(OUT_DIR/f'Figure_country_Top{n}_persistence_classes.png',dpi=250,bbox_inches='tight');plt.close(fig)


def main():
    t=time.perf_counter();OUT_DIR.mkdir(parents=True,exist_ok=True)
    df,n=create_long();df.to_csv(OUT_DIR/'country_ranks_all_representations.csv',index=False)
    all_s=[];all_p=[];all_o=[];all_d=[]
    for top in TOP_N_VALUES:
        if top>n:continue
        d,s,p,o=analyze_topn(df,top)
        all_d.append(d);all_s.append(s);all_p.append(p);all_o.append(o)
        figure(d,s,top)
    pd.concat(all_d,ignore_index=True).to_csv(OUT_DIR/'annual_topN_temporal_persistence.csv',index=False)
    pd.concat(all_s,ignore_index=True).to_csv(OUT_DIR/'annual_topN_persistence_summary.csv',index=False)
    pd.concat(all_p,ignore_index=True).to_csv(OUT_DIR/'annual_vs_quarter_finance_rank_stability.csv',index=False)
    pd.concat(all_o,ignore_index=True).to_csv(OUT_DIR/'quarterly_topN_consensus_outside_annual.csv',index=False)
    print(f'[PASS] {n} countries; {len(df)} country-window rows; {time.perf_counter()-t:.1f}s; output={OUT_DIR}')

if __name__=='__main__': main()
