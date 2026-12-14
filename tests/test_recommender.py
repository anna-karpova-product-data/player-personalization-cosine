import unittest
import numpy as np
from recommender import recommend,simulate,metrics
class TestRecommend(unittest.TestCase):
    def test_no_consumed_events(self):
        a,b,t=simulate(players=80,items=20); rec=recommend(a,5)
        for i,row in enumerate(rec):self.assertTrue(all(a[i,int(j)]==0 for j in row))
    def test_cold_start_popularity(self):
        a=np.array([[0.,0.,0.],[1.,1.,0.],[1.,0.,0.]])
        self.assertEqual(list(recommend(a,2)[0]),[0,1])
    def test_zero_vector_and_input(self):
        self.assertEqual(len(recommend(np.zeros((2,5)),3)[0]),3)
        with self.assertRaises(ValueError):recommend(np.array([[-1.]]))
    def test_deterministic(self):
        a,b,t=simulate(players=80,items=20); self.assertEqual(recommend(a,5).tolist(),recommend(a,5).tolist())
if __name__=='__main__':unittest.main()
