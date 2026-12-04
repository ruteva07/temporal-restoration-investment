#!/usr/bin/env python3
"""Q1/Q2 publication figures reusing validated stage-04 three-year-State evidence.

Figures use computed Stage 04 evidence without an independent raster pass.
Annual is a reference, not ecological truth.
Negative: Recent (2020-2022) persistent Poor (code 1) × decline × loss.
Positive: Baseline (2001-2003) persistent Poor (code 1) × improvement × gain.
The positive signal is not documented restoration or KMGBF Target-2 area under restoration.
"""
from __future__ import annotations
from src.release_paths import workspace_path, repository_path
from pathlib import Path
import time
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(workspace_path('analysis'))
EVID=ROOT/'outputs'/'evidence'
OUT=ROOT/'outputs'/'figures_final'/'Q1_Q2_3yr_State'
WINDOWS=['Annual','Jan_Mar','Apr_Jun','Jul_Sep','Oct_Dec']; Q=WINDOWS[1:]
DISPLAY={'Annual':'Annual','Jan_Mar':'Jan–Mar','Apr_Jun':'Apr–Jun','Jul_Sep':'Jul–Sep','Oct_Dec':'Oct–Dec'}
FOCAL={'STP_Convergent_Degradation':'Recent persistent Poor + decline + loss',
       'STP_Historical_Recovery_Signal':'Historical persistent Poor + improvement + gain'}
COLOUR={'STP_Convergent_Degradation':'#0072B2','STP_Historical_Recovery_Signal':'#E69F00'}

def read(name, cols):
    path=EVID/name
    if not path.exists():raise FileNotFoundError(f'{path} missing. Complete Stage 04 before this plotting supplement.')
    df=pd.read_csv(path)
    missing=set(cols)-set(df)
    if missing:raise ValueError(f'{name} lacks columns {missing}: {list(df)}')
    return df

def setup():
    extent=read('04a_focal_stp_extent.csv',['focal_class','window','area_ha','pct_joint_domain','joint_domain_pixels'])
    spatial=read('04b_focal_stp_spatial_retention.csv',['focal_class','season','annual_retention_pct','jaccard'])
    persist=read('04d_annual_focal_stp_persistence.csv',['focal_class','seasonal_reproduction_count','pct_of_annual_focal'])
    compound=read('04f_joint_stp_compounding_synthesis.csv',['focal_class','season','state_criterion_retention_pct','trend_criterion_retention_pct','performance_criterion_retention_pct','joint_stp_retention_pct'])
    for n,df,dim,key in [('extent',extent,5,'window'),('spatial',spatial,4,'season'),('persistence',persist,5,'seasonal_reproduction_count'),('compound',compound,4,'season')]:
        for f in FOCAL:
            block=df[df.focal_class==f]
            if len(block)!=dim or block[key].duplicated().any():
                raise ValueError(f'Expected {dim} unique {n} rows for {f}; got {len(block)}')
    if extent.joint_domain_pixels.nunique()!=1:raise ValueError('Joint-domain denominator differs across representations')
    if extent.joint_domain_pixels.iloc[0]<=0:raise ValueError('Invalid denominator')
    for f in FOCAL:
        total=persist[persist.focal_class==f].pct_of_annual_focal.sum()
        if not 99.95 <= total <= 100.05:raise ValueError(f'Q2 persistence does not sum to 100 for {f}: {total}')
    return extent,spatial,persist,compound

def plot_extent(extent):
    fig,ax=plt.subplots(figsize=(9.2,5.4))
    for f,label in FOCAL.items():
        sub=extent[extent.focal_class==f].set_index('window').reindex(WINDOWS)
        ax.plot([DISPLAY[w] for w in WINDOWS],sub.area_ha/1e6,marker='o',lw=2.2,label=label,color=COLOUR[f])
        if sub.area_ha.isna().any():raise ValueError(f'Incomplete extent series: {f}')
    ax.set_ylabel('Joint-diagnosis area (million ha)')
    ax.set_title('Q1 | Temporal representation and the geography-eligible ecological signals')
    ax.legend(loc='best',fontsize=9); ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'Q1_joint_signal_extent.png',dpi=280);plt.close(fig)

def plot_spatial(spatial):
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),sharex=True)
    for f,label in FOCAL.items():
        sub=spatial[spatial.focal_class==f].set_index('season').reindex(Q)
        x=np.arange(4)
        axes[0].plot(x,sub.annual_retention_pct,marker='o',lw=2,color=COLOUR[f],label=label)
        axes[1].plot(x,sub.jaccard,marker='o',lw=2,color=COLOUR[f],label=label)
    for ax in axes:ax.set_xticks(range(4),[DISPLAY[x] for x in Q]);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Annual footprint retained (%)');axes[1].set_ylabel('Jaccard spatial overlap (0–1)')
    axes[0].set_ylim(0,100);axes[1].set_ylim(0,1)
    fig.suptitle('Q1 | Similar aggregate extent need not imply the same locations',fontweight='bold')
    fig.legend(loc='lower center',ncol=2,bbox_to_anchor=(.5,-.03),fontsize=8)
    fig.tight_layout(rect=[0,.07,1,.93]);fig.savefig(OUT/'Q1_joint_spatial_retention.png',dpi=280,bbox_inches='tight');plt.close(fig)

def plot_persistence(persist):
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
    for ax,(f,label) in zip(axes,FOCAL.items()):
        d=persist[persist.focal_class==f].set_index('seasonal_reproduction_count').reindex(range(5))
        bars=ax.bar(range(5),d.pct_of_annual_focal,color=COLOUR[f])
        for b,v in zip(bars,d.pct_of_annual_focal): ax.text(b.get_x()+b.get_width()/2,b.get_height()+.5,f'{v:.1f}%',ha='center',fontsize=9)
        ax.set_title(label,fontsize=10)
        ax.set_xticks(range(5),['None','One','Two','Three','All four'])
        ax.tick_params(axis='x',labelrotation=18);ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Share of Annual focal diagnosis (%)')
    fig.suptitle('Q2 | Number of quarterly representations reproducing the Annual location',fontweight='bold')
    fig.tight_layout(rect=[0,0,1,.91]);fig.savefig(OUT/'Q2_joint_persistence.png',dpi=280);plt.close(fig)

def plot_component(compound):
    labels=['State','Trend','Performance','Joint STP']
    cols=['state_criterion_retention_pct','trend_criterion_retention_pct','performance_criterion_retention_pct','joint_stp_retention_pct']
    fig,axes=plt.subplots(2,1,figsize=(11,7.6),sharex=True)
    for ax,(f,title) in zip(axes,FOCAL.items()):
        sub=compound[compound.focal_class==f].set_index('season').reindex(Q)
        x=np.arange(4);width=.2
        for j,(lab,col) in enumerate(zip(labels,cols)):
            ax.bar(x+(j-1.5)*width,sub[col],width,label=lab)
        ax.set_ylim(0,105);ax.set_ylabel('Retained Annual focal pixels (%)');ax.set_title(title,fontsize=10)
        ax.grid(axis='y',alpha=.2)
    axes[1].set_xticks(range(4),[DISPLAY[w] for w in Q]);axes[0].legend(ncol=4,loc='upper center',fontsize=8)
    fig.suptitle('Q2 | Component retention versus joint diagnostic retention',fontweight='bold')
    fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/'Q2_component_retention.png',dpi=280);plt.close(fig)

def main():
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    extent,spatial,persist,compound=setup()
    plot_extent(extent);plot_spatial(spatial);plot_persistence(persist);plot_component(compound)
    lines=['3-YEAR STATE ECOLOGICAL-PARAMETRIC Q1/Q2','Annual is reference representation, not truth.',
           'Degradation: recent persistent Poor + confirmed decline + loss.',
           'Positive signal: historical persistent Poor + confirmed improvement + gain.',
           'This does not measure ecosystem restoration or KMGBF Target 2 restored area.','']
    for f,title in FOCAL.items():
        ann=extent[(extent.focal_class==f)&(extent.window=='Annual')].iloc[0]
        reproduced=persist[(persist.focal_class==f)&(persist.seasonal_reproduction_count==4)].iloc[0]
        lines.append(f'{title}: Annual={ann.area_ha/1e6:.3f} Mha; 4/4 location reproduction={reproduced.pct_of_annual_focal:.2f}%')
        for _,r in spatial[spatial.focal_class==f].iterrows():
            lines.append(f'   {DISPLAY[r.season]} retention={r.annual_retention_pct:.2f}%; Jaccard={r.jaccard:.4f}')
    (OUT/'Q1_Q2_HEADLINE_3YR_STATE.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines));print(f'[PASS] {time.perf_counter()-start:.1f}s -> {OUT}')

if __name__=='__main__':main()
