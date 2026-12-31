"""Run with .blender/bin/python -m tests.blender_smoke."""
from sim.render import Scene
from pathlib import Path
import numpy as np
from PIL import Image
def main():
    for c in [8,9,10,11]:
        s=Scene(c,density=1.0,spp=6,device="METAL")
        stats=[];a=0
        for i in range(100):
            r=s.pose(i+100*c)
            if not r:continue
            stats.append(len(r['objects']))
            assert r['projection_error']<.002
            if a<2:
                a+=1
                f=Path(f'tmp/sim_preview/mtl_{c}_{i}.png')
                s.render(f,r)
                img=np.asarray(Image.open(f));assert img[:,:,3].max()==255
                assert img[0,:,3].max()==0 and img[-1,:,3].max()==0
        print('RESULTS',c,len(stats),np.bincount(stats),flush=True)
        assert len(stats)>=4,c
if __name__=='__main__':main()
