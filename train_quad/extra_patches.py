"""Classification-only supplement. Extra observations never supervise geometry."""
from pathlib import Path
import hashlib
import cv2 as cv
import numpy as np
from . import NAMES
from .rectify import class_pair,jitter

def check_package(path,sha):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha:raise ValueError('patch supplement hash mismatch')

class ExtraSet:
    def __init__(self,train,path,neg_copies=4):
        if train.split!='train' or not train.augment:raise ValueError('expected augmented train data')
        self.train=train
        with np.load(path,allow_pickle=False) as r:
            if (str(r['split'])!='train' or str(r['scope'])!='classification_only'
                    or r['names'].tolist()!=NAMES):raise ValueError('invalid calibration subset')
            self.patches=r['patches'];self.cls=r['cls']
        if self.patches.shape!=(len(self.cls),96,96,3) or self.patches.dtype!=np.uint8:
            raise ValueError('bad patch layout')
        self.order=np.repeat(np.arange(len(self.cls)),np.where(self.cls<0,neg_copies,1))
    def __len__(self):return len(self.train)+len(self.order)
    def __getitem__(self,key):
        epoch,i,late=key
        if i<len(self.train):return (*self.train[key],1)
        j=self.order[i-len(self.train)]
        label=int(self.cls[j])
        glyph,color=class_pair(label) if label>=0 else (6,-1)
        crop,_=jitter(self.patches[j],np.random.default_rng([self.train.seed,epoch,i]),True)
        # Never regress the location of a model-supplied crop as a human reference.
        return cv.cvtColor(crop,cv.COLOR_BGR2RGB),glyph,color,np.zeros(8,np.float32),0
