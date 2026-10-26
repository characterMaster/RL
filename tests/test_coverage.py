import unittest
from itertools import product
from math import prod
import numpy as np
from src.coverage import (coverage, truth, exact_selected_mean,
                         conditional_reused_coverage, binomial_tail)

class CoverageTests(unittest.TestCase):
    def test_exact_expectation_by_enumerating_ordered_draws(self):
        probs=[.2,.3,.5] # two valid structures and failure
        total=0.
        conditional=0.;mass=0.
        for draws in product(range(3),repeat=4):
            pr=prod(probs[d] for d in draws)
            counts=[draws.count(0),draws.count(1)]
            value=float(coverage(counts,4,2))
            total+=pr*value
            if sum(counts)>=3: conditional+=pr*value;mass+=pr
        self.assertAlmostEqual(total,float(truth(probs[:2],2)),places=12)
        self.assertAlmostEqual(conditional/mass,conditional_reused_coverage(probs[:2],4,3,2),places=12)
    def test_edges(self):
        self.assertEqual(float(coverage([0,0],4,4)),0.)
        self.assertEqual(float(coverage([2,2],4,4)),2.)
        self.assertAlmostEqual(float(coverage([2,1],4,1)),.75)
        self.assertEqual(binomial_tail(4,2,0),0.)
        self.assertEqual(binomial_tail(4,2,1),1.)
        with self.assertRaises(ValueError):coverage([3,3],4,2)
        with self.assertRaises(ValueError):coverage([1],4,5)
    def test_random_denominator(self):
        mean,mass=exact_selected_mean([1.,5.],[.2,.8])
        # masks {1},{2},{1,2}: masses .04,.64,.16
        self.assertAlmostEqual(mass,.84)
        self.assertAlmostEqual(mean,(.04+5*.64+3*.16)/.84)
        self.assertNotAlmostEqual(mean,(.2+5*.8)/1.)
    def test_population_identity(self):
        d=np.array([-.4,.9,.2,-.1]);keep=np.array([1,1,0,0],bool)
        gap=d[keep].mean()-d.mean()
        self.assertAlmostEqual(gap,(1-keep.mean())*(d[keep].mean()-d[~keep].mean()))
if __name__=='__main__':unittest.main()
