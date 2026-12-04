#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Temporal restoration-investment workflow: fail-closed, from-scratch, checkpointed pipeline.

NO previous results are assumed. A successful exit alone is never enough: every
stage must produce and validate its declared deliverables before the next runs.

Default: execute 00 -> 19 in order in a NEW, isolated analysis output directory.
Interrupted runs: --resume reuses ONLY verified, stamped stage products.
"""
from __future__ import annotations
from src.release_paths import workspace_path, repository_path

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S = ROOT / 'scripts'
Q = S / 'economic'
V = S / 'Visual'
P = S / 'Publication'
OUTPUT_ROOT = Path(workspace_path('analysis'))
OUT = OUTPUT_ROOT / 'outputs'
E = OUT / 'economic'
D = OUT / 'diagnostics'
EV = OUT / 'evidence'
CD = OUT / 'common_domains'
JR = OUT / 'joint_stp'
FR = OUT / 'figures_exploratory'
FP = OUT / 'figures_final'
QUARTERS = ('Annual', 'Jan_Mar', 'Apr_Jun', 'Jul_Sep', 'Oct_Dec')
PMINS = (1,10,25)

STAGES = [
 ('00', S/'00_validate_inputs.py'),
 ('01', S/'01_build_common_domains.py'),
 ('01a', S/'01a_explain_domain_change.py'),
 ('02', S/'02_area_evidence.py'),
 ('02b', S/'02b_contextual_area_evidence.py'),
 ('03', S/'03_spatial_allocation.py'),
 ('03b', S/'03b_contextual_spatial_allocation.py'),
 ('04', S/'04_joint_stp_core.py'),
 ('04a', S/'04a_q03_extent_summary_JupyterSafe.py'),
 ('04b', S/'04b_q03_spatial_retention_summary_JupyterSafe.py'),
 ('04c', S/'04c_q03_breakdown_mechanism_summary_JupyterSafe.py'),
 ('04d', S/'04d_q03_annual_persistence_summary_JupyterSafe.py'),
 ('04e', S/'04e_q03_seasonal_consensus_summary_JupyterSafe.py'),
 ('04f', S/'04f_q03_compounding_synthesis_JupyterSafe.py'),
 ('05', Q/'05_economic_input_audit.py'),
 ('06', Q/'06_build_persistent_lulc_screen.py'),
 ('06b', Q/'06b_lulc_transition_origin_destination_audit.py'),
 ('07', Q/'07_build_economic_eligibility.py'),
 ('08', Q/'08_apply_patch_feasibility.py'),
 ('09', Q/'09_economic_portfolio_evidence.py'),
 ('10', Q/'10_cost_assumption_sensitivity.py'),
 ('11', Q/'11_multiscale_financial_redistribution.py'),
 ('12', Q/'12_country_priority_robustness.py'),
 ('13', Q/'13_area_vs_finance_priority_closure.py'),
 ('14', Q/'14_restoration_monitoring_closure.py'),
 ('15A', V/'15A_ecological_sensitivity_exploration.py'),
 ('15B', V/'15B_restoration_monitoring_exploration.py'),
 ('15C', V/'15C_degradation_decision_exploration.py'),
 ('15D', V/'15D_financial_allocation_exploration.py'),
 ('16', P/'STP_temporal_robustness_Q1_Q2.py'),
 ('17', P/'Figure3_three_panel_financial_propagation.py'),
 ('18', P/'Plot_country_priority_rank_matrix.py'),
 ('19', P/'Country_TopN_temporal_priority_analysis.py'),
]
IDS = tuple(n for n,_ in STAGES)
NAME_TO_SCRIPT = dict(STAGES)
RUN_DIR = D / 'pipeline'
STAMP_DIR = RUN_DIR / 'receipts'
FORCEABLE = {'01','02','02b','03','03b','04'}
ENV = os.environ.copy()
ENV['PYTHONPATH'] = str(ROOT) + (os.pathsep + ENV['PYTHONPATH'] if ENV.get('PYTHONPATH') else '')
ENV['PYTHONUNBUFFERED'] = '1'
ENV['PYTHONUTF8'] = '1'
ENV['PYTHONIOENCODING'] = 'utf-8'

# Contract structure: exact expected files plus mandatory non-empty glob groups.
# Contracts are defined from the unmodified scientific scripts and are NOT
# inferred from a prior run or from a file merely named in the printed log.
def contract(stage):
    paths=[]; globs=[]
    if stage=='00': paths=[D/x for x in ('00_input_manifest.csv','00_grid_validation.csv','00_categorical_value_audit.csv')]
    elif stage=='01':
        paths=[CD/f'01_common_domain_{x}_EA250m.tif' for x in ('state','state_baseline','trend','performance','joint')]
        paths += [D/'01_common_domain_summary.csv',D/'01_common_domain_run_metadata.json',D/'01_common_domain_output_validation.csv']
    elif stage=='01a': paths=[D/'01a_domain_change_audit.csv',D/'01a_domain_change_audit.json']
    elif stage=='02': paths=[EV/'02_area_evidence_long.csv',EV/'02_Q01_evidence_database.csv',D/'02_area_partition_validation.csv']
    elif stage=='02b': paths=[EV/'02b_contextual_area_evidence_long.csv',EV/'02b_Q01_context_evidence_database.csv',D/'02b_context_partition_validation.csv']
    elif stage=='03': paths=[EV/'03_spatial_allocation_summary.csv',EV/'03_Q02_evidence_database.csv',D/'03_spatial_allocation_validation.csv']
    elif stage=='03b': paths=[EV/'03b_contextual_spatial_allocation_summary.csv',EV/'03b_Q02_context_evidence_database.csv',D/'03b_context_spatial_partition_validation.csv']
    elif stage=='04':
        paths=[EV/'04a_focal_stp_extent.csv',EV/'04b_focal_stp_spatial_retention.csv', EV/'04d_annual_focal_stp_persistence.csv', EV/'04f_joint_stp_compounding_synthesis.csv',D/'04_joint_stp_partition_validation.csv']
        paths += [JR/f'JointSTP_{w}_EA250m.tif' for w in QUARTERS]
    elif stage=='04a': paths=[EV/'04a_Q03a_extent_summary.csv']
    elif stage=='04b': paths=[EV/'04b_Q03b_spatial_retention_summary.csv']
    elif stage=='04c': paths=[EV/'04c_Q03c_dominant_failure_by_season.csv']
    elif stage=='04d': paths=[EV/'04d_Q03d_persistence_summary.csv']
    elif stage=='04e': paths=[EV/'04e_Q03e_consensus_summary.csv']
    elif stage=='04f': paths=[EV/'04f_Q03s_compounding_interpretation.csv']
    elif stage=='05': paths=[E/'05_lulc_manifest.csv', E/'05_lulc_grid_audit.csv']
    elif stage=='06': paths=[E/'06_stable_economic_lulc.tif', E/'06_lulc_transition_status.tif',E/'06_lulc_stability_summary.csv']
    elif stage=='06b': paths=[E/'06b_transition_audit_summary.csv',E/'06b_confirmed_transition_origin_destination.csv']
    elif stage=='07':
        paths=[E/f'07_eligible_STP_{w}.tif' for w in QUARTERS] + [E/'07_economic_eligibility_funnel.csv']
    elif stage=='08':
        paths=[E/'08_country_id_EA250m.tif',E/'08_country_id_lookup.csv',E/'08_patch_feasibility_summary.csv']
        paths += [E/f'08_eligible_STP_{w}_Pmin{p}.tif' for p in PMINS for w in QUARTERS]
    elif stage=='09':
        paths=[E/x for x in ('09_primary_portfolio_manifest.json','09_portfolio_budget_summary.csv',
                             '09_portfolio_displacement_summary.csv','09_annual_persistence_exposure.csv',
                             '09_primary_country_portfolio.csv','09_primary_country_displacement.csv')]
    elif stage=='10': paths=[E/'10_cost_sensitivity_primary_pmin_robustness.csv', E/'10_cost_sensitivity_identity_audit.csv']
    elif stage=='11': paths=[E/'11_multiscale_financial_summary.csv',E/'11_country_financial_redistribution.csv']
    elif stage=='12': paths=[E/'12_country_priority_ranking.csv', E/'12_country_priority_identity_audit.csv']
    elif stage=='13': paths=[E/'13_area_vs_finance_country_ranking.csv',E/'13_area_vs_finance_topk_overlap.csv']
    elif stage=='14': paths=[OUT/'restoration_monitoring'/'14_restoration_monitoring_summary.csv', OUT/'restoration_monitoring'/'14_restoration_monitoring_input_class_qa.csv']
    elif stage in ('15A','15B','15C','15D'):
        folder={'15A':'A_ecological_sensitivity','15B':'B_restoration_monitoring','15C':'C_degradation_decision','15D':'D_financial_allocation'}[stage]
        globs.append((FR/folder/'png','*.png',1))
        if stage=='15A':
            paths += [FR/'intermediates'/'A_ecological_sensitivity'/n for n in ('A00_class_composition.csv','A00_pairwise_disagreement.csv','A00_country_disagreement.csv','A00_trend_transition.csv','A00_identity_audit.csv')]
            paths += [FR/folder/'png'/n for n in ('A01_State_class_composition.png','A06_composition_vs_spatial_disagreement.png')]
            paths += [FR/folder/'png'/f'A08_Trend_transition_Annual_to_{w}.png' for w in QUARTERS[1:]]
    elif stage=='16': globs.append((FP/'Q1_Q2_3yr_State','*.png',1))
    elif stage=='17': globs.append((FP/'financial_propagation_3yr_State','*.png',1))
    elif stage=='18':
        globs.append((E/'COUNTRY_PRIORITY_MATRIX_3YR_STATE','Figure_country_priority_matrix_*.png',1))
    elif stage=='19': globs.append((E/'COUNTRY_TEMPORAL_PRIORITY_3YR_STATE','*.png',1))
    return paths,globs


def is_good_file(p):
    try:
        if not p.is_file() or p.stat().st_size<=0: return False,'missing or empty'
        if p.suffix.lower() in ('.tif','.tiff'):
            import rasterio
            with rasterio.open(p) as ds:
                if ds.count<1 or ds.width<=0 or ds.height<=0: return False,'invalid raster dimensions'
        if p.suffix.lower()=='.json':
            with p.open(encoding='utf-8') as f: json.load(f)
        if p.suffix.lower()=='.csv':
            with p.open(encoding='utf-8-sig',newline='') as f:
                reader=csv.reader(f)
                if not next(reader,None):return False,'empty CSV header'
        return True,''
    except Exception as exc: return False,f'{type(exc).__name__}: {exc}'


def validate_stage(stage):
    exact, globs=contract(stage)
    observed=[]; problems=[]
    for p in exact:
        valid,reason=is_good_file(p)
        if valid:observed.append(p)
        else: problems.append(f'{p} ({reason})')
    for folder,pattern,minimum in globs:
        matches=list(folder.glob(pattern)) if folder.is_dir() else []
        good=[]
        for p in matches:
            valid,reason=is_good_file(p)
            if valid:good.append(p)
        if len(good)<minimum:problems.append(f'{folder}/{pattern}: {len(good)} valid, expected {minimum}')
        observed.extend(good)
    if stage=='01' and not problems:
        try:
            with (D/'01_common_domain_run_metadata.json').open(encoding='utf-8') as f: m=json.load(f)
            if set(m['common_domain_pixels'])!={'State','StateBaseline','Trend','Performance','Joint'}:
                problems.append('Stage 01 invalid metadata: 5 expected domain keys')
            if int(m['common_domain_pixels']['Joint'])<=0:problems.append('Stage 01 joint domain empty')
        except Exception as exc:problems.append(f'Stage 01 domain metadata: {exc}')
    if stage=='09' and not problems:
        try:
            with (E/'09_primary_portfolio_manifest.json').open(encoding='utf-8') as f:m=json.load(f)
            if m['primary_pmin_pixels']!=1:problems.append(f"Stage 09 is Pmin{m['primary_pmin_pixels']}, expected Pmin1")
            import pandas as pd
            b=pd.read_csv(E/'09_portfolio_budget_summary.csv')
            if 'pmin_pixels' in b.columns and 1 not in set(pd.to_numeric(b.pmin_pixels)):
                problems.append('Stage 09 budget summary has no Pmin1 data')
        except Exception as exc:problems.append(f'Stage 09 primary manifest: {exc}')
    if stage=='15A' and not problems:
        try:
            with (FR/'intermediates'/'A_ecological_sensitivity'/'A00_identity_audit.csv').open(encoding='utf-8-sig',newline='') as f:
                audits=list(csv.DictReader(f))
            if not audits or any(str(row.get('pass','')).strip().casefold() not in ('true','1','yes') for row in audits):
                problems.append('15A identity audit absent or failed')
        except Exception as exc: problems.append(f'15A audit: {exc}')
    return observed,problems


def fileinfo(p):
    st=p.stat()
    return {'relative_path':str(p.relative_to(OUT)), 'size':st.st_size,'mtime_ns':st.st_mtime_ns}


def code_signature():
    # One common signature for source, scripts and YAML: any science/config edit
    # invalidates all checkpoints on the next --resume (safe, if conservative).
    h=hashlib.sha256()
    for p in sorted([ROOT/'run_pipeline.py']+list((ROOT/'src').rglob('*.py'))+list((ROOT/'scripts').rglob('*.py'))+list((ROOT/'config').rglob('*.yaml'))+list((ROOT/'scripts').rglob('*.csv'))):
        h.update(p.relative_to(ROOT).as_posix().encode()); h.update(p.read_bytes())
    return h.hexdigest()


def receipt_path(stage):return STAMP_DIR/f'{stage}.json'


def receipt_valid(stage,signature,upstream):
    path=receipt_path(stage)
    if not path.is_file():return False,'no completed-stage receipt'
    try:
        r=json.loads(path.read_text(encoding='utf-8'))
        if r.get('status')!='PASS' or r.get('code_signature')!=signature or r.get('upstream_id')!=upstream:
            return False,'changed source/configuration or dependency history'
        files,problems=validate_stage(stage)
        if problems:return False,'output contract: '+ '; '.join(problems[:2])
        recorded={x['relative_path']:x for x in r['products']}
        if not files or set(recorded)!={str(p.relative_to(OUT)) for p in files}:
            return False,'output set changed'
        if any(recorded[str(p.relative_to(OUT))]!=fileinfo(p) for p in files):
            return False,'output size or timestamp changed'
        return True,r['id']
    except Exception as exc:return False,f'bad receipt: {exc}'


def make_receipt(stage,elapsed,files,signature,upstream):
    STAMP_DIR.mkdir(parents=True,exist_ok=True)
    doc={'status':'PASS','stage':stage,'ended_at':datetime.now().isoformat(),
         'elapsed_seconds':round(elapsed,2),'code_signature':signature,
         'upstream_id':upstream,'products':[fileinfo(p) for p in files]}
    doc['id']=hashlib.sha256(json.dumps(doc,sort_keys=True).encode()).hexdigest()
    tmp=receipt_path(stage).with_suffix('.tmp')
    tmp.write_text(json.dumps(doc,indent=2),encoding='utf-8')
    tmp.replace(receipt_path(stage))
    return doc['id']


def archive_outputs():
    if not OUT.exists():return None
    if not any(OUT.iterdir()):return None
    suffix=datetime.now().strftime('%Y%m%d_%H%M%S')
    parent=OUTPUT_ROOT.parent
    archive=parent/f'{OUTPUT_ROOT.name}_ARCHIVE_{suffix}'
    i=1
    while archive.exists():
        archive=parent/f'{OUTPUT_ROOT.name}_ARCHIVE_{suffix}_{i}';i+=1
    archive.mkdir(parents=True)
    OUT.rename(archive/'outputs')
    print(f'[ARCHIVED] Previous run outputs -> {archive / "outputs"}',flush=True)
    return archive


def verify_install():
    problems=[]
    for stage,path in STAGES:
        if not path.is_file():problems.append(f'missing {stage}: {path}')
    for p in ROOT.glob('config/*.yaml'):
        if p.stat().st_size==0:problems.append(f'empty config {p}')
    cfg=ROOT/'config'/'seasonal_analysis.yaml'
    if not cfg.is_file():problems.append('missing seasonal_analysis.yaml')
    # Workspace paths are resolved centrally; YAML root defaults must be null.
    else:
        import yaml
        project=yaml.safe_load(cfg.read_text(encoding='utf-8'))['project']
        if project.get('input_root') is not None or project.get('project_root') is not None:
            problems.append('Use STP_WORKSPACE rather than YAML root overrides')
    from src.portfolio_config import PRIMARY_PMIN,PMIN_VALUES
    if PRIMARY_PMIN!=1 or tuple(PMIN_VALUES)!=(1,10,25):problems.append('Pmin1 primary or sensitivity values not configured')
    if 'resolve_metric_raster' in (Q/'13_area_vs_finance_priority_closure.py').read_text(encoding='utf-8'):
        problems.append('Stage13 incorrect restoration-monitoring version')
    if problems:raise RuntimeError('PACKAGE CHECK FAILED:\n'+'\n'.join(problems))
    print('[PACKAGE] PASS | 7-class Ecological–Parametric; Pmin1 primary; isolated output directory',flush=True)


def cmd_for(stage,rebuild=False):
    cmd=[sys.executable,str(NAME_TO_SCRIPT[stage])]
    if stage=='04':cmd.extend(['--confirm-default-focal-mapping','--write-joint-rasters'])
    if rebuild and stage in FORCEABLE:cmd.append('--force')
    return cmd


def run_controller(args):
    verify_install()
    if args.verify:
        for stage in IDS:
            files,issues=validate_stage(stage)
            marker=receipt_path(stage).exists()
            print(f'{stage:>4}  products={len(files):>3}  receipt={"yes" if marker else "no "} '
                  + ('PASS' if not issues and marker else 'NOT COMPLETE'))
        return 0
    if args.preflight:
        subprocess.run([sys.executable,str(ROOT/'preflight.py')],env=ENV,cwd=str(ROOT),check=True)
        return 0
    if args.through not in IDS:raise SystemExit('Invalid --through stage: '+str(args.through))
    if args.start is not None and args.start not in IDS:raise SystemExit('Invalid --from stage')
    if args.start and IDS.index(args.start)>IDS.index(args.through):raise SystemExit('--from follows --through')
    # Even for --from 09: the dependency chain starts at 00. Valid stage receipts
    # are used ONLY with --resume. This prevents silent skipped prerequisites.
    requested=IDS[:IDS.index(args.through)+1]
    print(f'[PLAN] From the beginning through {args.through}: {len(requested)} stages; '
          f'{"validated resume" if args.resume else "fresh execution"}',flush=True)
    print('[OUTPUT]',OUTPUT_ROOT,flush=True)
    if args.start:print(f'[DEPENDENCIES] --from {args.start} does not bypass earlier stages.',flush=True)
    if args.dry_run:
        for stage in requested:print(f'  {stage:>4} {NAME_TO_SCRIPT[stage].relative_to(ROOT)}')
        return 0
    if args.archive_existing and args.resume:
        raise SystemExit('Choose either --resume OR --archive-existing, not both.')
    if args.archive_existing:
        archive_outputs()
    elif OUT.exists() and any(OUT.iterdir()) and not args.resume:
        raise SystemExit('Existing outputs detected. No blind overwrite permitted. '
                         'Use --resume to reuse verified stages, or --archive-existing to start fresh.')
    if args.archive_existing and args.resume:
        raise SystemExit('Choose either --resume OR --archive-existing, not both.')
    STAMP_DIR.mkdir(parents=True,exist_ok=True)
    signature=code_signature();upstream='initial';session=time.perf_counter()
    status_file=RUN_DIR/'latest_pipeline_status.json'
    table=[]
    for k,stage in enumerate(requested,1):
        marker=receipt_path(stage)
        if args.resume:
            valid,value=receipt_valid(stage,signature,upstream)
            if valid:
                print(f'[{k}/{len(requested)}] SKIP VERIFIED {stage} (receipt + outputs + dependency chain)',flush=True)
                table.append({'stage':stage,'status':'REUSED','elapsed_seconds':0})
                upstream=value
                continue
            print(f'[{k}/{len(requested)}] BUILD {stage}: {value}',flush=True)
        else:
            print(f'[{k}/{len(requested)}] BUILD {stage}',flush=True)
        # On incomplete restart, a partial old output may trip each script's
        # pre-existing overwrite guard. Only force-capable science scripts receive
        # --force. Never assume their partial output was valid.
        try:
            marker.unlink(missing_ok=True)
            command=cmd_for(stage,rebuild=bool(args.resume))
            print('  COMMAND:',subprocess.list2cmdline(command),flush=True)
            tic=time.perf_counter()
            log_folder=RUN_DIR/'stage_logs'
            log_folder.mkdir(parents=True,exist_ok=True)
            with (log_folder/f'{stage}.log').open('w',encoding='utf-8') as stage_log:
                with subprocess.Popen(command,env=ENV,cwd=str(NAME_TO_SCRIPT[stage].parent),
                                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                      text=True,encoding='utf-8',errors='replace',bufsize=1) as proc:
                    for line in proc.stdout:
                        print(line,end='',flush=True)
                        stage_log.write(line)
                    rc=proc.wait()
            elapsed=time.perf_counter()-tic
            if rc:
                raise RuntimeError(f'Stage {stage} script returned {rc}. Log: {log_folder / (stage+".log")}')
            produced,problems=validate_stage(stage)
            if problems:raise RuntimeError('Stage '+stage+' exited 0 but required products FAIL validation:\n  - '+'\n  - '.join(problems[:12]))
            if not produced:raise RuntimeError(f'Stage {stage} produced no validated artifacts')
            upstream=make_receipt(stage,elapsed,produced,signature,upstream)
            table.append({'stage':stage,'status':'PASS','elapsed_seconds':round(elapsed,2),'products':len(produced)})
            print(f'  PASS {stage}: {len(produced)} verified products | {elapsed:.2f}s',flush=True)
        except Exception as exc:
            table.append({'stage':stage,'status':'FAIL','error':str(exc)})
            status_file.write_text(json.dumps({'status':'FAILED','failed_stage':stage,'steps':table},indent=2),encoding='utf-8')
            print(f'\n[STOP] {exc}\n[RECOVERY] Run: python run_pipeline.py --resume',file=sys.stderr,flush=True)
            return 1
    dur=time.perf_counter()-session
    status_file.write_text(json.dumps({'status':'PASS','complete_to':args.through,'steps':table,
                                       'seconds':round(dur,2),'primary_pmin':1},indent=2),encoding='utf-8')
    print(f'\n[COMPLETE] {len(requested)} stages checked; wall time {dur:.1f}s',flush=True)
    return 0


def main(argv=None):
    a=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    a.add_argument('--through',default='19',help='Last stage (default 19: the entire pipeline).')
    a.add_argument('--from',dest='start',help='Requested start: earlier dependencies are still built/verified.')
    a.add_argument('--resume',action='store_true',help='Reuse only valid, signed outputs, auto-rebuild incomplete stages.')
    a.add_argument('--archive-existing',action='store_true',help='Move previous run outputs to a timestamped archive, then rebuild every stage.')
    a.add_argument('--dry-run',action='store_true',help='Show all stages without running.')
    a.add_argument('--verify',action='store_true',help='Display product + receipt status (read-only).')
    a.add_argument('--preflight',action='store_true',help='Check raw 3-year State, Trend and Performance source inputs.')
    a.add_argument('--force',action='store_true',help='Compatibility alias of --archive-existing, never silently overwrite.')
    args=a.parse_args(argv)
    if args.force:args.archive_existing=True
    return run_controller(args)

if __name__=='__main__':
    raise SystemExit(main())
