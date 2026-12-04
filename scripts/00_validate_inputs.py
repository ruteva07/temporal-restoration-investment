#!/usr/bin/env python3
"""00 — Read-only input audit for both historical and recent seven-class State.

Keeps original output filenames, rejects missing or nonaligned inputs, records
categorical values and path provenance. Never modifies source rasters.
"""
from __future__ import annotations
from src.release_paths import workspace_path, repository_path
import argparse, hashlib, json, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, rasterio

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from src import state3yr_config as S
DEFAULT_INPUT_ROOT=Path(workspace_path('Produc_metrics'))
DEFAULT_OUTPUT_ROOT=Path(workspace_path('analysis'))

def catalog(input_root:Path):
 for window in S.WINDOWS:
  yield 'State','primary_recent',window,S.state_path(window,'Recent'),tuple(range(1,8))
  yield 'State','historical_baseline',window,S.state_path(window,'Baseline'),tuple(range(1,8))
  yield 'Trend','primary',window,input_root/'TREND'/window/f'TrendNDVI_Trend_2001_2022_TrendDirection3Class_PMKNW_{window}_EA250m.tif',(1,2,3)
  yield 'Performance','primary',window,input_root/'PEFORM'/window/f'PerfNDVI_Performance_2022_vs_Baseline_Performance_class_5bin_{window}_EA250m.tif',(1,2,3,4,5)
 for name,file in [('LULC','LULC_major_reporting_2022_EA250m.tif'),('CountryID','Country_ID_EA250m.tif'),('EcoregionID','Ecoregion_ID_EA250m.tif')]:
  yield 'Context',name,'Fixed',input_root/'MajorLULC'/file,None

def sha256_file(path):
 digest=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):digest.update(block)
 return digest.hexdigest()

def unique_counts(ds, full=True):
 counts={};num=0
 if full:
  windows=(w for _,w in ds.block_windows(1))
 else:
  windows=[rasterio.windows.Window(0,0,min(ds.width,128),min(ds.height,128))]
 for win in windows:
  data=ds.read(1,window=win,masked=True).compressed()
  if not len(data):continue
  val,n=np.unique(data,return_counts=True)
  for a,b in zip(val,n):
   key=int(a);counts[key]=counts.get(key,0)+int(b);num+=int(b)
 return counts,num

def main():
 p=argparse.ArgumentParser(description='Input and exact-grid audit for State3yr pipeline',allow_abbrev=False)
 p.add_argument('--input-root',type=Path,default=DEFAULT_INPUT_ROOT)
 p.add_argument('--output-root',type=Path,default=DEFAULT_OUTPUT_ROOT)
 p.add_argument('--state-root',type=Path,default=None)
 p.add_argument('--skip-unique',action='store_true',help='Read a 128x128 preview rather than scan all categorical pixels')
 p.add_argument('--hash',action='store_true',help='SHA-256 all files (slow)')
 a,unknown=p.parse_known_args()
 if unknown:print('Ignored Jupyter/environment arguments:',unknown)
 if a.state_root is not None:S.STATE3YR_ROOT=a.state_root
 dest=a.output_root/'outputs'/'diagnostics';dest.mkdir(parents=True,exist_ok=True)
 grids=[];manifest=[];categories=[];ref=None;t0=time.perf_counter()
 all_items=list(catalog(a.input_root))
 for index,(metric,product,window,path,allowed) in enumerate(all_items,1):
  if not path.is_file():raise FileNotFoundError(f'Missing mandatory {metric} {product} {window}: {path}')
  with rasterio.open(path) as ds:
   sig=(ds.width,ds.height,str(ds.crs),tuple(ds.transform))
   if ref is None:ref=sig
   ok=(sig==ref)
   if not ok:raise ValueError(f'Raster exact grid mismatch: {path}')
   if ds.count!=1:raise ValueError(f'Expected 1-band TIFF: {path}')
   counts,n=unique_counts(ds,full=not a.skip_unique)
   if allowed is not None and not set(counts).issubset(allowed):
    raise ValueError(f'Unexpected {metric} class codes: {sorted(set(counts)-set(allowed))} in {path}')
   if metric=='Context' and product in ['CountryID','EcoregionID'] and any(c<=0 for c in counts):
    raise ValueError(f'Unexpected nonpositive context ID {product}: {path}')
   grids.append({'metric':metric,'product':product,'window':window,'width':ds.width,'height':ds.height,'crs':str(ds.crs),'transform':str(ds.transform),'pixel_area_ha':abs(ds.res[0]*ds.res[1])/10000,'grid_match':ok,'nodata':ds.nodata})
   manifest.append({'metric':metric,'product':product,'window':window,'required':True,'categorical':True,'path':str(path),'size_bytes':path.stat().st_size,'sha256':sha256_file(path) if a.hash else None})
   for cls,num in sorted(counts.items()):categories.append({'metric':metric,'product':product,'window':window,'class_code':cls,'pixels':num,'scan_scope':'full' if not a.skip_unique else 'top_left_128_sample'})
  print(f'[{index:02d}/{len(all_items)}] PASS {metric:11} {product:20} {window:8}  {time.perf_counter()-t0:.1f}s',flush=True)
 pd.DataFrame(manifest).to_csv(dest/'00_input_manifest.csv',index=False)
 pd.DataFrame(grids).to_csv(dest/'00_grid_validation.csv',index=False)
 pd.DataFrame(categories).to_csv(dest/'00_categorical_value_audit.csv',index=False)
 (dest/'00_run_metadata.json').write_text(json.dumps({'timestamp':datetime.now().isoformat(),'scan_scope':'full' if not a.skip_unique else 'sample','state_root':str(S.STATE3YR_ROOT),'input_root':str(a.input_root),'elapsed_seconds':time.perf_counter()-t0,'status':'PASS'},indent=2))
 print('INPUT AUDIT PASSED:',len(all_items),'raster layers;',round(time.perf_counter()-t0,1),'seconds')
if __name__=='__main__':main()
