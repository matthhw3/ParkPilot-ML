"""Exercise the workbench's real physics, geometry extraction and API validation."""
import math
import unittest

import numpy as np
from camera import render
from expert import Layout, angle_delta
from model import Pose
from interactive import Workbench, parse_layout, run_expert, estimate_scene


class WorkbenchTests(unittest.TestCase):
    def test_expert_default_scene(self):
        wb=Workbench("missing-policy.json","missing-vision.pt","cpu")
        c=wb.config()
        self.assertFalse(c["available"]["vision"])
        r=wb.run(c["default"])
        self.assertEqual(r["status"],"success")
        self.assertTrue(r["parked"])
        self.assertGreater(r["duration_s"],0)
        self.assertGreater(len(r["transitions"]),0)

    def test_invalid_car(self):
        with self.assertRaisesRegex(ValueError,"Car overlaps"):
            parse_layout({"start":[5,5,0],"target":[100,100,0],"obstacles":[]})

    def test_non_finite_input(self):
        with self.assertRaisesRegex(ValueError,"finite"):
            parse_layout({"start":[float("nan"),5,0],"target":[100,100,0],"obstacles":[]})

    def test_no_path(self):
        scene=parse_layout({"start":[40,40,0],"target":[250,140,0],
                            "obstacles":[[140,0,160,200]]})
        self.assertEqual(run_expert(scene)["status"],"no_path")

    def test_calibration_and_heading_with_exact_mask(self):
        scene=Layout(Pose(45,80,210),Pose(240,120,45),[(90,30,130,80),(150,140,175,180)])
        for shifted in (False,True):
            rgb,mask,*_=render(scene,scene.start,np.random.default_rng(72),shifted=shifted)
            car,layout=estimate_scene(rgb,np.asarray(mask),72,shifted)
            self.assertLess(math.hypot(car.x-scene.start.x,car.y-scene.start.y),2)
            self.assertLess(abs(angle_delta(car.angle,scene.start.angle)),7)
            self.assertLess(math.hypot(layout.target.x-scene.target.x,layout.target.y-scene.target.y),2)
            self.assertEqual(len(layout.rects),len(scene.rects))

    def test_missing_perception(self):
        from PIL import Image
        rgb=Image.new("RGB",(320,213))
        with self.assertRaisesRegex(ValueError,"Missing car"):
            estimate_scene(rgb,np.zeros((213,320),dtype=np.uint8),72)


if __name__=="__main__":
    unittest.main()
