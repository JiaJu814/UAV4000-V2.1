from pathlib import Path
import numpy as np,json
np.set_printoptions(precision=4,suppress=True)
for p in sorted(Path(__file__).parent.glob('*.npz')):
 z=np.load(p); d=z['d']; a=d[:,:,4:6];pos=d[:,:,6:8];q=z['p']; t=d[:,-120:]; h=d[:,0:120]
 norm=lambda x:np.linalg.norm(x,axis=-1)
 inside=np.min(np.minimum(pos,4000-pos),2)
 edge=pos.max(2)>=3750
 first=np.argmax(edge,axis=1)+1
 print(p.stem,'early act',a[:,:120].mean((0,1)),'++',(a[:,:120]>0).all(2).mean(),'first',np.percentile(first,[0,50,100]),'at400',np.sum(inside[:,399]<=250),'end edge',np.sum((inside[:,-120:]<=250).all(1)))
 for block in [h,t]:
  x=block[:,:,:2];y=block[:,:,6:8];act=block[:,:,4:6]
  wall=block[:,:,8]>0;out=(x==4000)&(act>0)
  def total(i):return round(block[:,:,i].sum(1).mean(),4)
  print('act',act.mean((0,1)), 'exact outward',out.any(2).mean().round(3),'static',(norm(y-x)<1e-6).mean().round(3),'steps wall/explore/collect, new found/rx/kdone/query, r, bonuses, terminal, path',total(8),np.sum(block[:,:,9]==0,1).mean(),total(9),*[total(i) for i in [11,12,13,14,15,16,17,20]],norm(y-x).sum(1).mean().round(1))
 print('action deltas (pos zero, map blank, map shift,vel zero,rev)',norm(q[:,:,1:]-q[:,:,:1]).mean((0,1)),'wall+explore',((t[:,:,8]==1)&(t[:,:,9]==0)).mean())
 path=p.with_name(p.stem+'_return.npy')
 if path.exists():
  r=np.load(path);xy=r[:,:,:2];e=np.min(np.minimum(xy,4000-xy),axis=2)
  print('probe edge before after final', (e[:,[0,20,-1]]<=250).sum(0),'ever back',(e[:,21:]<=250).any(1).sum(),'collected',r[:,-1,3].mean(), 'distance to edge',np.median(e[:,[0,20,-1]],axis=0))

