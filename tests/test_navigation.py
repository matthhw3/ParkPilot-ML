import tempfile
import unittest
from pathlib import Path
import json
import numpy as np
import model as m
import expert
from navigation import (FEATURES,FEATURE_VERSION,prepare,observation,parked,checked_step,load_policy,
                        predict_action,rollout_policy)

def constant_policy(path,action):
    zero=np.zeros((4,FEATURES)).tolist()
    bias=[0]*4;bias[action]=10
    Path(path).write_text(json.dumps({"feature_version":FEATURE_VERSION,
        "mean":[0]*FEATURES,"scale":[1]*FEATURES,"hidden":[],
        "logits":{"weight":zero,"bias":bias},"duration":{"weight":zero,"bias":[8]*4}}))
    return load_policy(path)
class NavTests(unittest.TestCase):
    def test_dimensions_finite(self):
        layout=expert.Layout(m.Pose(50,50,0),m.Pose(220,130,20),[(95,60,120,95)])
        x=observation(prepare(layout),layout.start)
        self.assertEqual(x.shape,(FEATURES,))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(parked(m.Pose(220,130,20),layout.target))
        self.assertFalse(parked(layout.start,layout.target))
    def test_closed_loop_success_collision_and_stop(self):
        with tempfile.TemporaryDirectory() as d:
            forward=constant_policy(Path(d)/"p.json",0)
            stop=constant_policy(Path(d)/"s.json",3)
            pose=m.Pose(45,50,0);target=m.Pose(240,50,0)
            empty=expert.Layout(pose,target,[])
            blocked=expert.Layout(pose,target,[(100,20,125,80)])
            self.assertEqual(rollout_policy(empty,forward)["status"],"success")
            self.assertEqual(rollout_policy(blocked,forward)["status"],"collision")
            self.assertEqual(rollout_policy(empty,stop)["status"],"premature_stop")
            self.assertEqual(rollout_policy(empty,forward,max_steps=1)["status"],"timeout")
    def test_analytic_and_polygon_consistency(self):
        layout=expert.Layout(m.Pose(50,50,0),m.Pose(220,130,20),[(95,40,120,65)])
        geo=prepare(layout)
        p=layout.start
        for _ in range(12):
            a,hit=checked_step(p,36,36,.16,geo)
            b,hit_ref=m.advance(p,36,36,.16,geo.original)
            self.assertEqual(hit,hit_ref)
            self.assertLess(abs(a.x-b.x)+abs(a.y-b.y),1e-6)
            p=a
            if hit: break
