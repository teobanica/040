# Small orders: checks that the circulant complex Hadamard matrices of order 4 with h_0=1
# are the vectors (1,a,-1,a) and (1,a,1,-a), and that the 48 ones of order 6 are the 24
# chirps e^{pi i a t^2/6} w^{bt} and the 24 images of BF_6 under the symmetries of
# Theorem 1.3 (shifts, character twists, dilations, conjugation), all normalized by h_0=1.
import numpy as np
rng=np.random.default_rng(4)
def autoc(x): return np.array([np.sum(np.roll(x,-s)*np.conj(x)) for s in range(len(x))])
# order 4: random solutions by Newton, then test the 2 forms
N=4; ok=0; conv=0; F=np.exp(2j*np.pi*np.outer(np.arange(N),np.arange(N))/N)
for rep in range(2000):
    th=2*np.pi*rng.random(N-1)
    for it in range(60):
        x=np.r_[1,np.exp(1j*th)]; lam=F@x; f=np.abs(lam)**2-N
        J=2*np.real(np.conj(lam)[:,None]*1j*F[:,1:]*x[None,1:])
        th=th-np.linalg.lstsq(J,f,rcond=None)[0]
    x=np.r_[1,np.exp(1j*th)]
    if np.max(np.abs(np.abs(F@x)**2-N))<1e-10:
        a=x[1]; ok+= (np.allclose(x,[1,a,-1,a]) or np.allclose(x,[1,a,1,-a]))
        conv+=1
print("order 4:",conv,"solutions found,",ok,"of the 2 forms")
# order 6
X=np.load('unimodular-6.npy'); N=6; w=np.exp(2j*np.pi/N)
A=(1-np.sqrt(3)+1j*np.sqrt(2*np.sqrt(3)))/2
bf=np.array([1,1j*A,-A,-1j,-np.conj(A),1j*np.conj(A)])
orbit=[]
for base in [bf,np.conj(bf)]:
    for s in range(N):
        for a in range(N):
            for r in [1,5]:
                y=np.array([base[(r*t+s)%N] for t in range(N)])*w**(a*np.arange(N)); orbit.append(y/y[0])
chirps=[np.exp(1j*np.pi*a*np.arange(N)**2/N)*w**(b*np.arange(N)) for a in [1,5,7,11] for b in range(N)]
def isin(x,L): return any(np.max(np.abs(x-y))<1e-4 for y in L)
nc=sum(isin(x,chirps) for x in X); nb=sum(isin(x,orbit) for x in X)
print("order 6:",len(X),"matrices,",nc,"chirps,",nb,"in the orbit of BF_6, both:",sum(isin(x,chirps) and isin(x,orbit) for x in X))
