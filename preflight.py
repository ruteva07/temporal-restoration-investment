#!/usr/bin/env python3
"""Read-only presence and exact grid checks; full category audits remain stage 00."""
from pathlib import Path
import importlib.util
import rasterio
import geopandas as gpd
from src.release_paths import WORKSPACE, REPO_ROOT

def main():
    spec=importlib.util.spec_from_file_location("stage00", REPO_ROOT/"scripts/00_validate_inputs.py")
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    inp=WORKSPACE/"Produc_metrics"
    files=[path for _,_,_,path,_ in m.catalog(inp)]
    annual=[inp/"MajorLULC"/f"LULC_major_reporting_{y}_EA250m.tif" for y in range(2013,2023)]
    files=list(dict.fromkeys(files+annual))
    boundary=inp/"Africa_49States_Undisputed.gpkg"
    missing=[str(p) for p in files+[boundary] if not p.is_file()]
    if missing: raise SystemExit("Missing inputs:\n"+"\n".join(missing))
    reference=None
    for p in files:
        with rasterio.open(p) as ds:
            sig=(ds.width,ds.height,ds.crs,ds.transform)
            if reference is None: reference=sig
            if sig!=reference or ds.count!=1: raise ValueError(f"Grid or band mismatch: {p}")
            if ds.crs is None or ds.crs.to_epsg()!=6933 or tuple(ds.res)!=(250.0,250.0):
                raise ValueError(f"Expected EPSG:6933 / 250 m: {p}")
    gdf=gpd.read_file(boundary)
    if gdf.empty or gdf.crs is None: raise ValueError("Boundary dataset empty or missing CRS")
    print(f"Preflight PASS: {len(files)} aligned rasters and readable boundary layer. No full pixel scans performed.")

if __name__=="__main__": main()
