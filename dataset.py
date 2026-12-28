"""Small NumPy loader; no PyTorch dependency. Read samples directly from a ZIP."""
from io import BytesIO
import json
from zipfile import ZipFile
import numpy as np
from PIL import Image

class VisionData:
    def __init__(self, archive):
        self.archive=archive
        self._zip=None
        with ZipFile(archive) as z:
            self.items=[json.loads(line) for line in z.read("samples.jsonl").splitlines()]
    def __len__(self):
        return len(self.items)
    def __getstate__(self):
        state=self.__dict__.copy()
        state["_zip"]=None
        return state
    def __getitem__(self,index):
        if self._zip is None:
            self._zip=ZipFile(self.archive)
        sample=self.items[index]
        image=np.array(Image.open(BytesIO(self._zip.read(sample["rgb"]))).convert("RGB"))
        mask=np.array(Image.open(BytesIO(self._zip.read(sample["semantic_mask"]))))
        return image,mask,sample
    def close(self):
        if self._zip is not None:
            self._zip.close()
            self._zip=None

def episodes(archive,successful_only=False):
    with ZipFile(archive) as z:
        for line in z.open("episodes.jsonl"):
            episode=json.loads(line)
            if not successful_only or episode["planner_status"]=="success":
                yield episode
