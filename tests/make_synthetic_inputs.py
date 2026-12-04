"""Generate a tiny non-geographic fixture; never use for scientific interpretation."""
import argparse
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
import geopandas as gpd
from shapely.geometry import box

WINDOWS=('Annual','Jan_Mar','Apr_Jun','Jul_Sep','Oct_Dec')
def build(workspace):
    root=Path(workspace).resolve()
    if root.exists() and any(root.iterdir()): raise ValueError('Fixture directory must be empty; never write into production data')
    inp=root/'Produc_metrics'; state=root/'Codes/Africa/STATE_3year_Consensus'
    height,width=28,28
    rows,cols=np.indices((height,width)); ix=rows*width+cols
    profile=dict(driver='GTiff',width=width,height=height,count=1,dtype='uint16',crs='EPSG:6933',transform=from_origin(0,7000,250,250),nodata=0)
    def raster(p,a):
        p.parent.mkdir(parents=True,exist_ok=True)
        with rasterio.open(p,'w',**profile) as ds:ds.write(a.astype('uint16'),1)
    for k,w in enumerate(WINDOWS):
        recent=(ix+np.where(cols%3==0,k,0))%7+1
        hist=(ix+np.where(cols%4==0,k,0)+1)%7+1
        trend=(ix+np.where(cols%2==0,k,0))%3+1
        perf=(ix+np.where(rows%3==0,k,0))%5+1
        # Include both focal diagnoses for all windows, and genuine missingness.
        for a,val in [(recent,1),(trend,1),(perf,1)]:a[0,0]=val
        hist[0,1]=1;trend[0,1]=3;perf[0,1]=5
        if k:recent[k,3]=0
        for a,p in [(recent,state/w/f'State3yr_Recent_2020_2022_ecological_parametric_{w}_EA250m.tif'),(hist,state/w/f'State3yr_Baseline_2001_2003_ecological_parametric_{w}_EA250m.tif'),(trend,inp/'TREND'/w/f'TrendNDVI_Trend_2001_2022_TrendDirection3Class_PMKNW_{w}_EA250m.tif'),(perf,inp/'PEFORM'/w/f'PerfNDVI_Performance_2022_vs_Baseline_Performance_class_5bin_{w}_EA250m.tif')]:raster(p,a)
    major=inp/'MajorLULC'; lulc=np.array([1,4,5,6,2,3,7,8,9,10,11])[ix%11]; country=(rows//4)*7+cols//4+1; eco=(rows//7)*4+cols//7+1
    for y in range(2013,2023):
        a=lulc.copy();a[2,2]=4 if y<2018 else 1
        raster(major/f'LULC_major_reporting_{y}_EA250m.tif',a)
    raster(major/'Country_ID_EA250m.tif',country);raster(major/'Ecoregion_ID_EA250m.tif',eco)
    polys=[]
    for r in range(7):
        for c in range(7):polys.append(box(c*1000,7000-(r+1)*1000,(c+1)*1000,7000-r*1000))
    gpd.GeoDataFrame({'country':[f'Fixture {n:02d}' for n in range(1,50)],'ISO_A3':[f'X{n:02d}' for n in range(1,50)]},geometry=polys,crs='EPSG:6933').to_file(inp/'Africa_49States_Undisputed.gpkg',driver='GPKG')
    print(f'Synthetic inputs only: {root}')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace');build(p.parse_args().workspace)
