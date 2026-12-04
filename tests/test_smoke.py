"""Small deterministic checks; not a continental numerical replication."""
import unittest
import numpy as np
from src import area_stats, masks, spatial_stats, state3yr_config, temporal_patterns, joint_scenarios, portfolio_config

class SmokeTests(unittest.TestCase):
    def test_area_and_masks(self):
        self.assertEqual(area_stats.pixel_area_ha_from_resolution(250,250),6.25)
        a=np.array([0,1,2,3]); self.assertEqual(masks.categorical_valid(a,[1,2,3]).tolist(),[False,True,True,True])
    def test_focal_rules(self):
        s=np.array([1,2,1,1,1]);t=np.array([1,1,3,1,3]);p=np.array([2,1,4,3,2])
        self.assertEqual(state3yr_config.degrade(s,t,p).tolist(),[True,False,False,False,False])
        self.assertEqual(state3yr_config.recovery(s,t,p).tolist(),[False,False,True,False,False])
    def test_spatial_overlap(self):
        a=np.array([1,1,0,0],dtype=bool);b=np.array([1,0,1,0],dtype=bool)
        d=spatial_stats.binary_overlap_metrics(a,b)
        self.assertEqual(d['intersection_pixels'],1);self.assertEqual(d['union_pixels'],3)
        self.assertAlmostEqual(d['jaccard'],1/3)
        self.assertEqual(d['lost_pixels'],1); self.assertEqual(d['gained_pixels'],1)
    def test_joint_encoding(self):
        s=np.array([1,7]);t=np.array([2,3]);p=np.array([3,5])
        z=joint_scenarios.encode_joint_scenario(s,t,p)
        self.assertEqual(z.tolist(),[231,357]);self.assertEqual(joint_scenarios.decode_joint_scenario(357),(7,3,5))
    def test_temporal_count(self):
        a=np.array([1,2,3]);b=np.array([1,2,1]);c=np.array([2,2,3])
        self.assertEqual(temporal_patterns.seasonal_agreement_count(a,[b,c]).tolist(),[1,2,1])
    def test_primary_portfolio(self):
        self.assertEqual(portfolio_config.PRIMARY_PMIN,1)
        self.assertEqual(portfolio_config.PRIMARY_PMIN_AREA_HA,6.25)
        self.assertEqual(portfolio_config.PMIN_VALUES,(1,10,25))
if __name__=='__main__': unittest.main()
