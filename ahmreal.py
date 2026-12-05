# Maximal energy c_N = max Tr|S| = max sum_k |s^_k| of the real circulant chains s in {-1,1}^N,
# by exhaustive search (s_0=1), and the ratio c_N/(N sqrt N), which is 1 only at N=1,4.
# Usage: python3 ahmreal.py > ahmreal.txt (used by draw.py)
import numpy as np, itertools
print(" N   c_N        c_N/(N sqrt N)")
for N in range(2,27):
    best=0; B=1<<16
    tot=1<<(N-1)
    for start in range(0,tot,B):
        idx=np.arange(start,min(tot,start+B))
        bits=((idx[:,None]>>np.arange(N-1))&1)
        s=np.c_[np.ones(len(idx)),1-2*bits]
        e=np.sum(np.abs(np.fft.fft(s,axis=1)),axis=1)
        best=max(best,e.max())
    print(f"{N:2d}  {best:9.4f}  {best/N**1.5:.4f}")
