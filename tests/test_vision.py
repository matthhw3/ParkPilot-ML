import unittest
import numpy as np
from PIL import Image
from vision_data import PALETTE, color_mask, update_stats, init_stats, summarize

class VisionTests(unittest.TestCase):
    def test_palette_baseline(self):
        mask=np.zeros((100,100),np.uint8)
        mask[10:20,10:20]=1
        mask[40:50,40:50]=2
        mask[60:80,60:80]=3
        self.assertTrue(np.array_equal(color_mask(PALETTE[mask]),mask))

    def test_metrics_perfect(self):
        y=np.array([[0,1],[2,3]],dtype=np.uint8)
        s=init_stats()
        update_stats(s,y,y,{'car_xy_px':[1,0],'target_xy_px':[1,1]})
        result=summarize(s,0)
        self.assertEqual(result['foreground_miou'],1)
        self.assertEqual(result['car_center_mean_px'],0)
        self.assertEqual(result['parking_zone_center_mean_px'],0)

    def test_model_shape(self):
        try:
            import torch
            from vision_ml import UNet,predict_mask
        except ImportError:
            self.skipTest('PyTorch is optional until model training')
        torch.set_num_threads(1)
        output=predict_mask(UNet().eval(),Image.new('RGB',(320,213)))
        self.assertEqual(output.shape,(213,320))
        self.assertEqual(output.dtype,np.uint8)
        self.assertTrue(set(np.unique(output)).issubset({0,1,2,3}))

if __name__=='__main__': unittest.main()
