"""Small edge-case tests for analysis choices that can change conclusions."""
import unittest
import numpy as np
import pandas as pd
from researcher3_analysis import drug_band, iqr_flags, rates, wilson

class AnalysisTests(unittest.TestCase):
    def test_missing_outcome_not_negative(self):
        r=pd.DataFrame({'group':['a']*3,'target_DE_HO':[1,0,np.nan]})
        row=rates(r,'group').iloc[0]
        self.assertEqual(row.labeled,2)
        self.assertEqual(row.missing_outcome,1)
        self.assertEqual(row.percent,50)

    def test_drug_boundaries(self):
        self.assertEqual(drug_band(pd.Series([0,1,2,4,5,9,10,200])).tolist(),['0','1','2-4','2-4','5-9','5-9','10+','10+'])

    def test_missing_and_constant_iqr(self):
        f,lo,hi=iqr_flags(pd.Series([1,1,1,1,np.nan]))
        self.assertFalse(f.any()); self.assertEqual((lo,hi),(1,1))

    def test_strict_fence(self):
        f,lo,hi=iqr_flags(pd.Series([0,1,2,3,100]))
        self.assertEqual(f.tolist(),[False,False,False,False,True])

    def test_wilson_extremes(self):
        lo,hi=wilson(0,10)
        self.assertAlmostEqual(lo,0); self.assertGreater(hi,0)
        lo,hi=wilson(10,10)
        self.assertLess(lo,1); self.assertAlmostEqual(hi,1)

if __name__=='__main__': unittest.main()
