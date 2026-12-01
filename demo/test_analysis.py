import unittest, json
from pathlib import Path
class TestResults(unittest.TestCase):
    def setUp(self): self.r=json.loads((Path(__file__).resolve().parents[1]/'results.json').read_text())
    def test_profiles(self):
        self.assertEqual(len(self.r['profiles']),600)
        self.assertEqual(len({p['id'] for p in self.r['profiles']}),600)
        for p in self.r['profiles']:
            for k in ['purchase','cross_sell','churn','response']: self.assertTrue(0<=p[k]<=1)
    def test_explanations_and_transitions(self):
        self.assertEqual(len(self.r['shap']),5)
        sums={}
        for t in self.r['transitions']: sums[t['state']]=sums.get(t['state'],0)+t['probability']
        for v in sums.values(): self.assertAlmostEqual(v,1)
