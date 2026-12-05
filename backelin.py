# Backelin families: for m^2 | N, x_j = c_{j mod m} g_j, with g a quadratic chirp of
# order N and c in (C^*)^m arbitrary, gives cyclic N-roots (circulant Hadamard rows
# when c is unimodular). We check the autocorrelation equations for random c.
import numpy as np
rng=np.random.default_rng(1)
def chirp(N):
    t=np.arange(N)
    return np.exp(1j*np.pi*t*t/N) if N%2==0 else np.exp(2j*np.pi*t*t/N)
def autocorr(x):
    N=len(x); y=1/x
    return np.array([np.sum(np.roll(x,-k)*y) for k in range(N)])
for N in [4,8,9,12,16,18,25,27,36,45,50]:
    for m in [m for m in range(2,N) if N%(m*m)==0]:
        g=chirp(N)
        c=rng.normal(size=m)+1j*rng.normal(size=m)   # complex, not unimodular
        x=c[np.arange(N)%m]*g; x=x/x[0]
        err=np.max(np.abs(autocorr(x)[1:]))
        u=np.exp(2j*np.pi*rng.random(m)); xu=u[np.arange(N)%m]*g
        H=np.array([np.roll(xu,-i) for i in range(N)])    # rows h_{j+i}... circulant
        H=np.array([[xu[(j-i)%N] for j in range(N)] for i in range(N)])
        errH=np.max(np.abs(H@H.conj().T-N*np.eye(N)))
        print(f"N={N:3d} m={m}  cyclic root error {err:.1e}   Hadamard error {errH:.1e}")
