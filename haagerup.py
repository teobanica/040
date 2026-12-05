# Haagerup homotopy: all cyclic p-roots, starting from the explicit zeros of psi.
# psi(x',y') = ((x_j y_j)_{j!=0}, (xhat_k yhat_{-k})_{k!=0}), x=(1,x'), y=(1,y').
# Start points: pairs (A,K) of subsets of Z_p^* with |A|=|K|, solved via Chebotarev.
# Path: psi(z) = t(s) v, v = (1,...,1,p,...,p), t(s) = s + i g s(1-s), s: 0 -> 1.
import numpy as np, itertools, sys
p=int(sys.argv[1]); shard=int(sys.argv[2]) if len(sys.argv)>2 else 0; nsh=int(sys.argv[3]) if len(sys.argv)>3 else 1; w=np.exp(2j*np.pi/p); F=w**np.outer(np.arange(p),np.arange(p))
nz=list(range(1,p)); rng=np.random.default_rng(1); g=rng.uniform(0.5,1.5)
def zero(A,K):
    x=np.zeros(p,complex); x[0]=1
    if K: x[list(K)]=np.linalg.solve(F[np.ix_(A,K)],-np.ones(len(A)))
    Kc=[j for j in nz if j not in K]; Ac=[k for k in nz if k not in A]
    y=np.zeros(p,complex); y[0]=1; mAc=[(-k)%p for k in Ac]
    if Kc: y[Kc]=np.linalg.solve(F[np.ix_(mAc,Kc)],-np.ones(len(Kc)))
    return np.r_[x[1:],y[1:]]
def psi(z):
    x=np.r_[1,z[:p-1]]; y=np.r_[1,z[p-1:]]
    xh=F@x; yh=F@y; return np.r_[x[1:]*y[1:], xh[1:]*yh[(-np.arange(1,p))%p]]
def jac(z):
    x=np.r_[1,z[:p-1]]; y=np.r_[1,z[p-1:]]; xh=F@x; yh=F@y; m=p-1
    J=np.zeros((2*m,2*m),complex)
    J[:m,:m]=np.diag(y[1:]); J[:m,m:]=np.diag(x[1:])
    ks=np.arange(1,p); mk=(-ks)%p
    J[m:,:m]=yh[mk][:,None]*F[np.ix_(ks,nz)]; J[m:,m:]=xh[ks][:,None]*F[np.ix_(mk,nz)]
    return J
v=np.r_[np.ones(p-1),p*np.ones(p-1)]
t=lambda s: s+1j*g*s*(1-s); dt=lambda s: 1+1j*g*(1-2*s)
def track(z):
    s=0.; h=0.02
    while s<1:
        h=min(h,1-s)
        # predictor (Euler) and corrector (Newton)
        dz=np.linalg.solve(jac(z),dt(s)*v); zp=z+h*dz; s1=s+h; ok=False
        for it in range(6):
            r=psi(zp)-t(s1)*v; d=np.linalg.solve(jac(zp),r); zp=zp-d
            if np.linalg.norm(d)<1e-10*(1+np.linalg.norm(zp)): ok=True; break
        if ok and np.linalg.norm(zp-z)<0.3*(1+np.linalg.norm(z)): z=zp; s=s1; h*=1.5
        else:
            h/=2
            if h<1e-9: return None
    for it in range(5): z=z-np.linalg.solve(jac(z),psi(z)-v)
    return z
ends=[]; fails=0; c=-1
for s_ in range(p):
    for A in itertools.combinations(nz,s_):
        for K in itertools.combinations(nz,s_):
            c+=1
            if c%nsh!=shard: continue
            z=track(zero(list(A),list(K)))
            if z is None: fails+=1; z=np.full(2*p-2,np.nan+0j)      # failed path, index kept
            ends.append(z)
ends=np.array(ends)
if nsh>1:
    np.save('ends-%d-%d.npy'%(p,shard),ends); print('shard',shard,len(ends),'fails',fails); sys.exit()
ends=ends[~np.isnan(ends).any(1)]
res=max(np.linalg.norm(psi(z)-v) for z in ends)
# distinct endpoints
key=np.round(ends,6); uniq=np.unique(key,axis=0)
x=np.c_[np.ones(len(uniq)),uniq[:,:p-1]]; y=np.c_[np.ones(len(uniq)),uniq[:,p-1:]]
unimod=np.sum(np.max(np.abs(y-np.conj(x)),axis=1)<1e-5)
sv=min(np.linalg.svd(jac(z),compute_uv=False)[-1] for z in ends)
print(p,'paths',len(ends)+fails,'fails',fails,'distinct',len(uniq),'unimodular',unimod,'max residual %.1e'%res,'min sing value %.2e'%sv)
