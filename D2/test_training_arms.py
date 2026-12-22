import unittest
from types import SimpleNamespace
import torch
import numpy as np
from training_arms import augment, outage_rng, adaptive_predict
from protocol import WINDOW, OUTAGE_STEPS


class TrainingTests(unittest.TestCase):
    def test_outage(self):
        data = np.arange(256*WINDOW*7).reshape(256,WINDOW,7)
        x = augment(data.copy(),3,outage_rng(2))
        np.testing.assert_array_equal(x,augment(data.copy(),3,outage_rng(2)))
        durations = set()
        for old,new in zip(data,x):
            changed = old!=new
            length = int(changed.any(axis=1).sum())
            durations.add(length)
            if length:
                columns = changed.any(axis=0)
                self.assertEqual(columns.sum(),3)
                np.testing.assert_array_equal(new[:-length],old[:-length])
                self.assertTrue((new[-length:,columns]==old[-length-1,columns]).all())
        self.assertEqual(durations,set(OUTAGE_STEPS))

    def test_stats(self):
        model = SimpleNamespace(forecast=torch.zeros_like,project_targets=lambda y:y)
        observed = np.ones((192,2),bool)
        observed[64:96,0] = False
        mask = np.ones((96,2),bool)
        mask[-24:] = False
        x = torch.ones(1,96,2)
        x[:,:48] = 999
        y = adaptive_predict(model,x,SimpleNamespace(observed=observed),np.array([96]),mask)
        torch.testing.assert_close(y[0,0],torch.tensor([16/28,24/36]))
        self.assertTrue(observed[:,1].all())


if __name__ == "__main__":
    unittest.main()
