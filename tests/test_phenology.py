"""Synthetic four-case test for the supplementary phenology workflow."""
import os
import subprocess
import sys
import tempfile
import unittest
import pandas as pd
from pathlib import Path
import numpy as np, rasterio
from rasterio.transform import from_origin
tr=from_origin(0,2000,250,250); shape=(8,8)
def write(p, a, transform=tr, nodata=0):
    p.parent.mkdir(parents=True,exist_ok=True)
    a=np.asarray(a); a=a[None,:,:] if a.ndim==2 else a
    with rasterio.open(p,'w',driver='GTiff',height=a.shape[1],width=a.shape[2],count=a.shape[0],dtype=a.dtype,crs='EPSG:6933',transform=transform,nodata=nodata) as d:d.write(a)

def make_inputs(w):
    ids=np.zeros(shape,dtype='uint8')
    for i,(country,q) in enumerate([('Senegal','Q3'),('Burkina_Faso','Q3'),('Ethiopia','Q2'),('Mali','Q3')]):
        r,c=divmod(i,2); ids[r*4:(r+1)*4,c*4:(c+1)*4]=i+1
        aligned=np.ones((4,4),dtype='uint8'); aligned[0,:]=0; sufficient=np.ones_like(aligned); sufficient[0,0]=0
        a=np.stack([aligned,sufficient,np.full_like(aligned,8),np.full_like(aligned,6),np.full_like(aligned,75),np.zeros_like(aligned)])
        write(w/'MCD12Q2_Phenology_Masks'/f'MCD12Q2_V31_{country}_{q}_DominantCycle.tif',a,from_origin(c*1000,2000-r*1000,250,250),255)
    write(w/'analysis/outputs/economic/08_country_id_EA250m.tif',ids)
    r,c=np.indices(shape)
    for i,window in enumerate(['Annual','Jan_Mar','Apr_Jun','Jul_Sep','Oct_Dec']):
        typ=(r+c+i)%3
        recent=np.where(typ==0,1,3).astype('uint8'); baseline=np.where(typ==1,1,3).astype('uint8'); trend=np.where(typ==0,1,np.where(typ==1,3,2)).astype('uint8'); perf=np.where(typ==0,1,np.where(typ==1,5,3)).astype('uint8'); joint=((recent-1)*15+(trend-1)*5+perf).astype('uint8')
        # All windows have valid Joint STP, while one component contains one extra missing pixel.
        if i==2: baseline[1,1]=0
        write(w/'analysis/outputs/joint_stp'/f'JointSTP_{window}_EA250m.tif',joint)
        for name,period,a in [('Recent','2020_2022',recent),('Baseline','2001_2003',baseline)]:write(w/'Codes/Africa/STATE_3year_Consensus'/window/f'State3yr_{name}_{period}_ecological_parametric_{window}_EA250m.tif',a)
        write(w/'Produc_metrics/TREND'/window/f'TrendNDVI_Trend_2001_2022_TrendDirection3Class_PMKNW_{window}_EA250m.tif',trend)
        write(w/'Produc_metrics/PEFORM'/window/f'PerfNDVI_Performance_2022_vs_Baseline_Performance_class_5bin_{window}_EA250m.tif',perf)
        write(w/'analysis/outputs/economic'/f'08_eligible_STP_{window}_Pmin1.tif',np.where(typ==0,1,0).astype('uint8'))


class PhenologyWorkflowTests(unittest.TestCase):
    def test_four_case_workflow(self):
        with tempfile.TemporaryDirectory() as folder:
            w = Path(folder)
            make_inputs(w)
            repo = Path(__file__).resolve().parents[1]
            result = subprocess.run([sys.executable, str(repo / 'run_phenology.py')],
                                    cwd=repo, env={**os.environ, 'STP_WORKSPACE': str(w)},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            out = w / 'analysis/outputs/phenology_robustness/four_quarter_comparison'
            a = pd.read_csv(out / '16_coverage_audit.csv')
            b = pd.read_csv(out / '17_denominator_audit.csv')
            self.assertEqual(len(a), 4)
            self.assertEqual(a.five_window_common_aligned_pixels.tolist(), [12]*4)
            self.assertEqual(b.complete_case_pixels.tolist(), [11,12,12,12])
            self.assertEqual(b.extra_excluded_pixels.tolist(), [1,0,0,0])
            result = pd.read_csv(out / '17_convergence_disagreement_all_quarters.csv')
            self.assertEqual(len(result), 64)
            m = result[result.country.eq('Ethiopia') & result.tested_quarter.eq('Q2')].set_index('diagnosis')
            self.assertAlmostEqual(m.loc['Either convergence (binary union)', 'status_disagreement_pct'], 100*2/3)
            self.assertAlmostEqual(m.loc['Three-class convergence (incl. reversals)', 'status_disagreement_pct'], 100)
            table = pd.read_csv(out / 'Table_S1_phenology_robustness.csv')
            self.assertEqual(len(table), 48)
            self.assertEqual(table['Phenology matched'].eq('Yes').sum(), 12)
            self.assertTrue((out / 'Table_S1_phenology_robustness.md').is_file())

if __name__ == '__main__':
    unittest.main()
