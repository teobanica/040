# Merges the shards of haagerup.py, and counts the distinct cyclic p-roots found,
# checks the residuals and the smallest singular value of the Jacobian at each of them,
# and counts the unimodular ones, which are the circulant complex Hadamard matrices with h_0=1.
# Uses ends-p-all.npy from retrack.py when present, and otherwise exactly the numbered shards
# ends-p-0.npy, ends-p-1.npy, ... from haagerup.py, never both. Failed paths are NaN rows.
import numpy as np, sys, glob, os
p=int(sys.argv[1]); w=np.exp(2j*np.pi/p); F=w**np.outer(np.arange(p),np.arange(p)); nz=list(range(1,p))
if os.path.exists('ends-%d-all.npy'%p): E=np.load('ends-%d-all.npy'%p)
else: E=np.concatenate([np.load(f) for f in sorted(glob.glob('ends-%d-[0-9]*.npy'%p))])
fails=int(np.isnan(E).any(1).sum()); E=E[~np.isnan(E).any(1)]
_,idx=np.unique(np.round(E,7),axis=0,return_index=True); D=E[np.sort(idx)]
x=np.c_[np.ones(len(E)),E[:,:p-1]]; y=np.c_[np.ones(len(E)),E[:,p-1:]]
xh=x@F; yh=y@F; mk=(-np.arange(p))%p
res=max(np.max(np.abs(x*y-1)), np.max(np.abs(xh*yh[:,mk]-p)))
m=p-1; ks=np.arange(1,p); J=np.zeros((len(E),2*m,2*m),complex)
J[:,np.arange(m),np.arange(m)]=y[:,1:]; J[:,np.arange(m),m+np.arange(m)]=x[:,1:]
J[:,m:,:m]=yh[:,mk[1:]][:,:,None]*F[np.ix_(ks,nz)][None]; J[:,m:,m:]=xh[:,1:][:,:,None]*F[np.ix_(mk[1:],nz)][None]
sv=np.linalg.svd(J,compute_uv=False)[:,-1]
xd=np.c_[np.ones(len(D)),D[:,:p-1]]; yd=np.c_[np.ones(len(D)),D[:,p-1:]]
uni=np.max(np.abs(yd-np.conj(xd)),axis=1)<1e-6
print('p',p,'endpoints',len(E),'failed paths',fails,'distinct',len(D),'max residual %.1e'%res,'min singular value %.2e'%sv.min(),'unimodular',int(uni.sum()))
np.save('unimodular-%d.npy'%p,xd[uni])
