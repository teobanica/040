# Re-tracks, with smaller steps, the paths of haagerup.py whose endpoints coincide
# (path jumping), and the failed paths (stored as NaN rows, one row per start), until all
# the endpoints are distinct. Writes ends-p-all.npy, one row per start.
import numpy as np, sys, itertools, glob
p=int(sys.argv[1]); nsh=int(sys.argv[2]) if len(sys.argv)>2 else 8     # number of shards of haagerup.py
src=open('haagerup.py').read()
head=src.split('ends=[]')[0].replace('p=int(sys.argv[1]); shard=int(sys.argv[2]) if len(sys.argv)>2 else 0; nsh=int(sys.argv[3]) if len(sys.argv)>3 else 1;','')
exec('\n'.join(l.lstrip() if l.startswith(' w=') else l for l in head.split('\n')))
starts=[]
for s_ in range(p):
    for A in itertools.combinations(nz,s_):
        for K in itertools.combinations(nz,s_): starts.append((list(A),list(K)))
E=np.zeros((len(starts),2*p-2),complex)
for sh in range(nsh):
    e=np.load('ends-%d-%d.npy'%(p,sh)); E[sh::nsh]=e
def dups(E):
    bad=np.isnan(E).any(1); good=np.where(~bad)[0]
    key=np.round(E[good],7); _,inv,cnt=np.unique(key,axis=0,return_inverse=True,return_counts=True)
    return np.sort(np.r_[good[cnt[inv.ravel()]>1],np.where(bad)[0]])
def track2(z,hmax,tol):
    s=0.; h=hmax
    while s<1:
        h=min(h,1-s,hmax)
        dz=np.linalg.solve(jac(z),dt(s)*v); zp=z+h*dz; s1=s+h; ok=False
        for it in range(4):
            r=psi(zp)-t(s1)*v; d=np.linalg.solve(jac(zp),r); zp=zp-d
            if np.linalg.norm(d)<1e-11*(1+np.linalg.norm(zp)): ok=True; break
        if ok and np.linalg.norm(zp-z)<tol*(1+np.linalg.norm(z)): z=zp; s=s1; h*=1.3
        else:
            h/=2
            if h<1e-12: return None
    for it in range(5): z=z-np.linalg.solve(jac(z),psi(z)-v)
    return z
hmax,tol=0.005,0.05
for rnd in range(6):
    D=dups(E); print('round',rnd,'duplicated or failed endpoints',len(D),flush=True)
    if len(D)==0: break
    for i in D:
        z=track2(zero(*starts[i]),hmax,tol)
        if z is not None: E[i]=z
    hmax/=2; tol/=2
np.save('ends-%d-all.npy'%p,E)
