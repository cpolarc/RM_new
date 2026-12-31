"""RTX smoke tests. No dataset access needed."""
import tempfile
import unittest
from pathlib import Path
import torch
from . import NAMES
from .engine import (EMA, lr_factor, adam, to_device, step, predict_batches, clip_top,
                     save_atomic, torch_input, fuse, label_digest, restore)
from .model import QuadDetector, QuadCriterion, decode, load_model

class Check(unittest.TestCase):
    def test_warm_start(self):
        from .engine import init_weights
        net=QuadDetector('detail','yolo11n.pt')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'initial.pt'
            save_atomic(dict(names=NAMES,variant='detail',epoch=7,state=net.state_dict(),
                             config=dict(dataset_index_sha256='same',smoke=0)),p)
            out,info=init_weights(p,'detail','same')
            self.assertTrue(torch.equal(next(out.parameters()),next(net.parameters())))
            self.assertEqual(info['initial_epoch'],7)
            with self.assertRaises(ValueError):init_weights(p,'detail','new')
            with self.assertRaises(ValueError):init_weights(p,'detail4','same')
    def test_schedule(self):
        self.assertLess(lr_factor(0,500,25),.1)
        self.assertAlmostEqual(lr_factor(25,500,25),1)
        self.assertAlmostEqual(lr_factor(499,500,25),.05)
        self.assertGreater(lr_factor(210,500,25),lr_factor(330,500,25))
    def test_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'SHA256SUMS').write_text('a')
            a=label_digest(d)
            (p/'SHA256SUMS').write_text('b')
            self.assertNotEqual(a,label_digest(d))
    def test_top(self):
        x=torch.rand((2,8,20))
        y=clip_top(x,3)
        self.assertEqual(tuple(y.shape),(2,3,20))
        self.assertTrue(torch.equal(y[...,8:].amax(-1),x[...,8:].amax(-1).topk(3,1).values))
    def test_step_and_restore(self):
        torch.manual_seed(621)
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        net=to_device(QuadDetector('detail','yolo11n.pt'),'cuda')
        ema=EMA(net)
        opt=adam(net,.001)
        loss=QuadCriterion(net.strides)
        images=torch.randint(0,256,(4,192,320,3),dtype=torch.uint8)
        targets=torch.zeros(4,4,9)
        targets[:,:,0]=-1
        targets[:,0,:]=torch.tensor([4,160,64,192,63,193,96,159,94])
        ids=torch.arange(4)+1
        self.assertTrue(torch_input(images,'cuda').is_contiguous(memory_format=torch.channels_last))
        w=next(net.parameters()).detach().clone()
        for _ in range(2):
            parts=step(net,ema,opt,loss,images,targets,.001)
            self.assertTrue(torch.isfinite(parts).all(),parts)
        self.assertFalse(torch.equal(next(net.parameters()),w))
        self.assertFalse(torch.equal(next(ema.net.parameters()),w))
        self.assertEqual(ema.updates,2)
        out=predict_batches(ema.net,[(images,targets,ids)],320)
        self.assertEqual(sorted(out),[1,2,3,4])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'last.pt'
            save_atomic(dict(variant='detail',names=NAMES,state=ema.net.state_dict()),p)
            restored,_=load_model(p,'cuda')
            img=torch_input(images,'cuda')
            with torch.inference_mode():
                expected=decode(ema.net(img),net.strides)
                torch.testing.assert_close(decode(restored(img),net.strides),expected,atol=.03,rtol=.002)
                fused=fuse(restored)
                torch.testing.assert_close(decode(fused(img),net.strides),expected,atol=.03,rtol=.002)
            save_atomic(dict(state=net.state_dict(),ema=ema.net.state_dict(),updates=2,
                             optimizer=opt.state_dict(),epoch=1,config={'variant':'detail'},
                             best_score=.34,best_epoch=1),p)
            frozen=next(net.parameters()).detach().clone()
            with torch.no_grad():next(net.parameters()).zero_()
            with self.assertRaises(ValueError):restore(p,net,ema,opt,{'variant':'detail4'})
            epoch,best,bepoch=restore(p,net,ema,opt,{'variant':'detail'})
            self.assertTrue(torch.equal(frozen,next(net.parameters())))
            self.assertEqual((epoch,best,bepoch),(1,.34,1))
if __name__=='__main__':unittest.main(verbosity=2)
