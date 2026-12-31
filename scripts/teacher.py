"""Frozen DINOv3-L/16. Fit two dual ridge probes from train-only geometry references.
The input json exposes no query geometry except for the axis-aligned box crops.
"""
import os, json, sys, numpy as np, time
from pathlib import Path
def unit(x):
    return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-7)
def ridge(train,x,y,reg):
    mean=train.mean(0)
    f=unit(train-mean)
    g=unit(x-mean)
    v=y.mean(0)
    return v+(g@f.T)@np.linalg.solve(f@f.T+np.eye(len(train))*reg,y-v)
def predict(cs,gs,c,g,cls,q):
    scores=ridge(cs,c,np.eye(8)[cls],.045)
    coords=ridge(gs,g,q,.022)
    probs=np.sort(scores,axis=1)
    return scores.argmax(1),coords,np.clip(probs[:,-1]-probs[:,-2],0,1)
def main():
    import cv2, torch
    import torch.nn.functional as F
    if os.getenv('DINOV3_ROOT'):sys.path.insert(0,os.environ['DINOV3_ROOT'])
    from dinov3.hub.backbones import dinov3_vitl16
    weights=os.environ['DINOV3_WEIGHTS']
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    print('GPU:',torch.cuda.get_device_name(0),torch.__version__,weights)
    net=dinov3_vitl16(pretrained=False)
    print(net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True))
    net.requires_grad_(False).eval().cuda()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    keys=json.load(open('queries.json')); labels=json.load(open('seeds.json'))
    cs=[];gs=[]; t=time.monotonic()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(keys),32):
            x=np.stack([cv2.resize(cv2.imread('crops/'+k+'.png'),(224,224),interpolation=cv2.INTER_CUBIC) for k in keys[i:i+32]])
            x=torch.from_numpy(x).cuda().permute(0,3,1,2).flip(1).float()/255
            f=net.forward_features((x-mean)/std)
            p=f['x_norm_patchtokens'].float().transpose(1,2).reshape(len(x),-1,14,14)
            glob=F.normalize(f['x_norm_clstoken'].float())
            inner=F.normalize(p[:,:,3:11,3:11].mean((2,3)))
            cs.append(torch.cat([glob,inner],1).cpu().numpy())
            gs.append(F.adaptive_avg_pool2d(p,4).flatten(1).cpu().numpy())
            if i%512==0: print(i,len(keys),round(time.monotonic()-t,1))
    c=np.vstack(cs); g=np.vstack(gs)
    ids=[i for i,k in enumerate(keys) if k in labels]
    values=[labels[keys[i]] for i in ids]
    cls=np.array([v['cls'] for v in values])
    q=np.array([v['xy'] for v in values]).reshape(-1,8)
    pred,xy,m=predict(c[ids],g[ids],c,g,cls,q)
    assert np.isfinite(xy).all() and np.isfinite(m).all()
    np.savez('features.npz',c=c,g=g,keys=keys)
    json.dump({k:dict(cls=int(j),xy=y.reshape(4,2).round(6).tolist(),margin=round(float(a),5),seed=k in labels) for k,j,y,a in zip(keys,pred,xy,m)},open('prelabels.json','w'))
    print('complete',len(keys),'reference',len(ids),'peak allocated MiB',int(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__': main()
