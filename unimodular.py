# Counts the circulant complex Hadamard matrices of order N with h_0=1, that is,
# the unimodular cyclic N-roots, by Newton's method from random starting phases,
# on the equations |lambda_k|^2=N for k=1,...,N-1. Usage: python3 unimodular.py N starts
import sys, numpy as np
N=int(sys.argv[1]); S=int(sys.argv[2]); rng=np.random.default_rng(N)
w=np.exp(2j*np.pi/N); F=w**np.outer(np.arange(1,N),np.arange(N))   # rows k=1..N-1
found={}
B=4000
for rep in range(S//B):
    th=2*np.pi*rng.random((B,N-1))
    for it in range(60):
        x=np.concatenate([np.ones((B,1)),np.exp(1j*th)],axis=1)
        lam=x@F.T                                        # B x (N-1)
        f=np.abs(lam)**2-N
        J=2*np.real(np.conj(lam)[:,:,None]*1j*F[None,:,1:]*x[:,None,1:])
        try: d=np.linalg.solve(J,f[:,:,None])[:,:,0]
        except np.linalg.LinAlgError:
            d=np.array([np.linalg.lstsq(J[b],f[b],rcond=None)[0] for b in range(B)])
        th=th-np.clip(d,-0.5,0.5)
    x=np.concatenate([np.ones((B,1)),np.exp(1j*th)],axis=1)
    f=np.abs(x@F.T)**2-N
    ok=np.max(np.abs(f),axis=1)<1e-9
    for v in np.round(np.mod(th[ok],2*np.pi)*1e5).astype(np.int64):
        v=tuple(np.mod(v,int(round(2*np.pi*1e5))))
        found[v]=1
# merge near-duplicates (rounding at the 2pi boundary)
pts=np.array(list(found.keys()),dtype=float)/1e5
pts=np.exp(1j*pts)   # the phases of x_1,...,x_{N-1}
keep=[]
for p in pts:
    if all(np.max(np.abs(p-q))>1e-3 for q in keep): keep.append(p)
print(N, len(keep))
np.save(f'unimodular-{N}.npy',np.array([np.r_[1,p] for p in keep]))
