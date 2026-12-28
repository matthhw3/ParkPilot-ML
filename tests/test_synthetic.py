from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from zipfile import ZipFile
from generate import render_layout, jsonl, write
from dataset import VisionData, episodes
from show_route import draw

class SyntheticTests(unittest.TestCase):
    def test_seed_reproducibility_and_layout_split(self):
        key=(78103,"train",0,2,192,1)
        epi,samples,blobs=render_layout(key)
        self.assertEqual((epi,samples,blobs),render_layout(key))
        self.assertNotEqual(epi["geometry_fingerprint"],render_layout((78103,"test",0,2,192,1))[0]["geometry_fingerprint"])
        self.assertEqual(len(samples),2)
        self.assertEqual(len(blobs),6)
        self.assertIn(epi["planner_status"],("success","no_path","clearance_rejected"))

    def test_zip_loader_and_route(self):
        episode,samples,files=render_layout((78103,"test",0,2,192,1))
        with TemporaryDirectory() as p:
            archive=Path(p)/"test.zip"
            with ZipFile(archive,"w") as z:
                for name,data in files:
                    write(z,name,data)
                write(z,"samples.jsonl",jsonl(samples))
                write(z,"episodes.jsonl",jsonl([episode]))
            d=VisionData(archive)
            rgb,mask,s=d[0]
            self.assertEqual(rgb.shape[:2],mask.shape)
            self.assertEqual(set(mask.ravel()),{0,1,2,3})
            self.assertIn('<svg',draw(next(episodes(archive))))
            d.close()
