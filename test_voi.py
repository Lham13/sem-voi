import json
import unittest
from copy import deepcopy
from pathlib import Path

from voi import decide, START, EXTRA, PRICES, replay, experiment, summarize


class PolicyTest(unittest.TestCase):
    def test_pay_only_for_positive_net_gain(self):
        costs = dict.fromkeys(EXTRA, 1)
        risks = {START:8, 'se_low':7, 'se_high':10, 'bse_high':6}
        self.assertEqual(decide(risks,costs,2), START)
        self.assertEqual(decide(risks,costs,1), 'bse_high')
        costs['bse_high'] = 10
        self.assertEqual(decide(risks,costs,0.5), 'se_low')

    def test_no_foresight(self):
        folds = self.load()
        original = replay(folds)
        changed = deepcopy(folds)
        for fold in changed:
            for row in fold['test']:
                row['reference'] = 100-row['reference']
                for v in EXTRA:
                    row['observations'][v] = {'fraction':0,'features':[0]*4}
        self.assertEqual([r['view'] for r in original], [r['view'] for r in replay(changed)])

    def load(self):
        return json.loads((Path(__file__).parent/'data'/'folds.json').read_text())

    def test_exploratory_policy(self):
        folds = self.load()
        for p in PRICES:
            paths, random = experiment(folds,p,prior=True)
            changed = deepcopy(folds)
            for fold in changed:
                for row in fold['test']:
                    row['reference'] = 0
                    for v in EXTRA:
                        row['observations'][v]['fraction'] = 0
            self.assertEqual([r['view'] for r in paths['voi']],
                             [r['view'] for r in replay(changed,p,prior=True)])
            self.assertAlmostEqual(summarize(paths['voi'])['total_M'],
                                   summarize(paths['risk_matched'])['total_M'])
            self.assertLessEqual(random['min_pp']-1e-8,summarize(paths['voi'])['mae_pp'])

    def test_groups(self):
        folds = self.load()
        self.assertEqual(len(folds),3)
        self.assertEqual(len({r['roi'] for f in folds for r in f['test']}),12)
        for f in folds:
            self.assertEqual(len(f['inner']),8)
            self.assertTrue(all(r['specimen']!=f['held_out'] for r in f['inner']))
            self.assertTrue(all(r['specimen']==f['held_out'] for r in f['test']))
            self.assertAlmostEqual(f['mean'],sum(r['reference'] for r in f['inner'])/8)

    def test_budget_and_abstention(self):
        folds = self.load()
        last = float('inf')
        for p in PRICES:
            paths, rnd = experiment(folds,p)
            cost = summarize(paths['voi'])['total_M']
            self.assertLessEqual(cost,last+1e-8)
            last = cost
            self.assertGreaterEqual(rnd['plans'],1)
            self.assertAlmostEqual(cost,summarize(paths['risk_matched'])['total_M'])
            self.assertAlmostEqual(cost,summarize(paths['voi_gate'])['total_M'])
            for r in paths['voi']:
                self.assertAlmostEqual(r['cost_M'],r['extra_M']+r['cost_se_low_M'])
                self.assertGreaterEqual(r['net_pp'],0)
                self.assertEqual(r['wrong'],r['error_pp']>5)
        abstain = summarize(replay(folds,gate=0))
        self.assertIsNone(abstain['mae_pp'])
        self.assertIsNone(abstain['wrong_accepted'])
        self.assertEqual(abstain['wrong'],0)
        self.assertGreater(abstain['total_M'],0)

    def test_random_bounds(self):
        for price in PRICES:
            paths, rnd = experiment(self.load(),price)
            for k in ['voi','risk_matched']:
                score = summarize(paths[k])['mae_pp']
                self.assertTrue(rnd['min_pp']-1e-9 <= score <= rnd['max_pp']+1e-9)


if __name__=='__main__':
    unittest.main()
