# For N = 0 modulo 4, computes the minimum over all sign sequences s of length N
# of the periodic sidelobe energy E(s) = sum_{t != 0} P(t)^2, where
# P(t) = sum_j s_j s_{j+t}, by exhaustive search, with s_0 = 1.
import numpy as np, sys
def run(N):
    best=None; cnt=0
    M=2**(N-1); chunk=2**16
    for start in range(0,M,chunk):
        idx=np.arange(start,min(M,start+chunk),dtype=np.int64)
        bits=((idx[:,None]>>np.arange(N-1))&1)
        s=np.hstack([np.ones((len(idx),1)),1-2*bits])
        f=np.fft.fft(s,axis=1)
        P=np.rint(np.fft.ifft(np.abs(f)**2,axis=1).real).astype(np.int64)
        E=(P[:,1:]**2).sum(1)
        m=E.min()
        if best is None or m<best: best=m; cnt=int((E==m).sum())
        elif m==best: cnt+=int((E==m).sum())
    return best,2*cnt
for N in range(4,int(sys.argv[1])+1,4):
    b,c=run(N); print(N,b,c,flush=True)
