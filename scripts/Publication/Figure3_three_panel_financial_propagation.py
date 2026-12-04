#!/usr/bin/env python3
"""Rebuild three-panel Figure 3 from NEW 3-year-State Q04 financial outputs.

Source tables are stages 07, 08 and 09, never hard-coded old study values.
The displayed monetary quantities are PROSPECTIVE direct implementation costs.
"""
from src.release_paths import workspace_path, repository_path
from pathlib import Path
import time
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Shared primary portfolio configuration, also importable when run standalone.
import sys as _sys
from pathlib import Path as _PortfolioPath
_ProjectDir = _PortfolioPath(__file__).resolve().parents[2]
if str(_ProjectDir) not in _sys.path:
    _sys.path.insert(0, str(_ProjectDir))
from src.portfolio_config import PRIMARY_PMIN, PRIMARY_PMIN_AREA_HA

ROOT=Path(workspace_path('analysis'))
E=ROOT/'outputs'/'economic'
OUT=ROOT/'outputs'/'figures_final'/'financial_propagation_3yr_State'
P=PRIMARY_PMIN
SEASONS=['Jan_Mar','Apr_Jun','Jul_Sep','Oct_Dec']
LABELS={'Jan_Mar':'Jan–Mar','Apr_Jun':'Apr–Jun','Jul_Sep':'Jul–Sep','Oct_Dec':'Oct–Dec'}

def read(name,columns):
    path=E/name
    if not path.exists():raise FileNotFoundError(f'Run economic stages 07–09 first; missing {path}')
    df=pd.read_csv(path)
    diff=set(columns)-set(df)
    if diff:raise ValueError(f'{name}: missing columns {diff}; available {list(df)}')
    return df

def select(df,pmin=P):
    x=df[df.pmin_pixels==pmin].copy()
    if x.empty:raise ValueError(f'No Pmin={pmin} rows (run economic stage 09)')
    return x

def main():
    t=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    funnel=read('07_economic_eligibility_funnel.csv',['window','stage','stage_order','area_ha'])
    feasible=select(read('08_patch_feasibility_summary.csv',['window','pmin_pixels','retained_area_ha']))
    budget=select(read('09_portfolio_budget_summary.csv',['window','pmin_pixels','prospective_project_cost_2024_usd']))
    disp=select(read('09_portfolio_displacement_summary.csv',['season','pmin_pixels','net_budget_change_pct_annual','gross_displacement_pct_annual_budget']))
    persistence=select(read('09_annual_persistence_exposure.csv',['pmin_pixels','seasonal_reproduction_count_q','pct_of_annual_portfolio_cost']))
    annual_funnel=funnel[funnel.window=='Annual'].sort_values('stage_order')
    if len(annual_funnel)!=4:raise ValueError(f'Expected four Stage-07 Annual funnel rows; got {len(annual_funnel)}')
    annual_feasible=feasible[feasible.window=='Annual']
    if len(annual_feasible)!=1:raise ValueError('No unique Annual primary Pmin portfolio')
    actual=annual_funnel.area_ha.to_list()+[annual_feasible.iloc[0].retained_area_ha]
    if np.any(np.diff(actual)>1.0):raise ValueError('Decision funnel must be nested and nonincreasing')
    if len(budget[budget.window=='Annual'])!=1:raise ValueError('Stage 09 missing Annual budget')
    if set(disp.season)!=set(SEASONS):raise ValueError(f'Displacement quarters incomplete: {set(disp.season)}')
    if set(persistence.seasonal_reproduction_count_q)!=set(range(5)):raise ValueError('0–4 portfolio persistence distribution incomplete')
    if abs(persistence.pct_of_annual_portfolio_cost.sum()-100)>0.1:raise ValueError('Annual cost persistence does not sum to 100%')
    labels=['Common ecological domain','Convergent degradation','Eligible land systems','+ stable land cover','Pmin1 pixel-eligible portfolio']
    fig=plt.figure(figsize=(16,9.5))
    gs=fig.add_gridspec(2,2,height_ratios=[1,1.1],hspace=.55,wspace=.3)
    ax=fig.add_subplot(gs[0,:]);ab=fig.add_subplot(gs[1,0]);ac=fig.add_subplot(gs[1,1])
    ax.barh(labels,np.array(actual)/1e6,color='#2477AD');ax.invert_yaxis()
    ax.set_xlabel('Area (million hectares)');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    for i,a in enumerate(actual):ax.text(a/1e6+max(actual)/1e6*.012,i,f'{a/1e6:,.1f}',va='center',fontsize=9)
    ax.set_xlim(0,max(actual)/1e6*1.16)
    ax.set_title('A | Annual diagnosis contracts through restoration-decision filters',loc='left',fontweight='bold')
    df=disp.set_index('season').reindex(SEASONS)
    x=df.net_budget_change_pct_annual.to_numpy(dtype=float)
    y=df.gross_displacement_pct_annual_budget.to_numpy(dtype=float)
    ab.scatter(x,y,s=65,color='#2477AD',zorder=3)
    for xx,yy,s in zip(x,y,SEASONS):ab.annotate(LABELS[s],(xx,yy),xytext=(5,5),textcoords='offset points',fontsize=9)
    ab.axvline(0,lw=.8,color='gray');ab.set_xlabel('Net prospective-cost change from Annual (%)')
    ab.set_ylabel('Gross cost-weighted spatial displacement\n(% of Annual portfolio cost)')
    ab.set_title('B | Net change understates spatial turnover',loc='left',fontweight='bold');ab.grid(alpha=.15)
    ps=persistence.set_index('seasonal_reproduction_count_q').reindex(range(5))
    bars=ac.bar(range(5),ps.pct_of_annual_portfolio_cost,color='#2477AD')
    for bar, val in zip(bars,ps.pct_of_annual_portfolio_cost):
        ac.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.5,f'{val:.1f}%',ha='center',fontsize=9)
    ac.set_xticks(range(5),['None','One','Two','Three','All four']);ac.set_ylabel('Share of Annual prospective cost (%)')
    ac.set_xlabel('Quarterly representations reproducing the Annual location')
    ac.set_ylim(0,max(10,ps.pct_of_annual_portfolio_cost.max()*1.18))
    ac.set_title('C | Annual portfolio reproducibility across quarters',loc='left',fontweight='bold');ac.grid(axis='y',alpha=.15)
    fig.suptitle('Temporal sensitivity propagates from ecological diagnosis into restoration-investment geography',fontweight='bold',fontsize=15)
    fig.text(.5,.008,'Pmin1: each 6.25-ha screened pixel qualifies regardless of patch connectivity. Costs are prospective, not observed expenditure.',ha='center',fontsize=9)
    filename=OUT/f'Figure3_three_panel_financial_propagation_3yrState_Pmin{P}.png'
    fig.savefig(filename,dpi=290,bbox_inches='tight',facecolor='white');plt.close(fig)
    print(f'[PASS] Wrote {filename}; runtime={time.perf_counter()-t:.1f}s')

if __name__=='__main__':main()
