"""Hazırlanmış EEG deposunun normal kullanım girişlerini doğrula."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/data_processing"))
from epoch_dataset import EpochDataset
from prepare_dataset import CHANNELS, RAW, read_signal_epochs


class Stage03Tests(unittest.TestCase):
    def test_label_free_psg_reader(self):
        start, data, rails, ok = next(read_signal_epochs(RAW / "SC4001E0-PSG.edf", CHANNELS[:1]))
        self.assertEqual(start,0)
        self.assertEqual(data.shape,(128,1,3000))
        self.assertEqual(data.dtype,np.float32)
        self.assertEqual(rails.shape,(128,1))
        self.assertTrue(ok.all())

    def test_mask_and_batch(self):
        loader = EpochDataset("pilot","train","wake30",CHANNELS,5)
        x,y,mask = next(loader.batches(8))
        self.assertEqual((x.shape,y.shape,mask.shape),((8,5,3000,2),(8,),(8,5)))
        self.assertFalse(mask[0,:-1].any())
        self.assertTrue(mask[:,-1].all())
        self.assertTrue((x[~mask]==0).all())
        self.assertEqual(len(loader.indices),loader.parameters["epochs"])
        with self.assertRaises(IndexError):
            loader.batch([-1])


if __name__=="__main__":
    unittest.main()

