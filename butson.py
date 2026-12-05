# Counts the circulant Butson matrices of order N, with entries q-th roots of unity,
# normalized by h_0=1, by exhaustive search over the first rows (q^(N-1) of them).
import numpy as np, itertools
def count(N,q,chunk=1<<20):
    tot=0; M=q**(N-1); z=np.exp(2j*np.pi*np.arange(q)/q)
    for start in range(0,M,chunk):
        idx=np.arange(start,min(M,start+chunk)); e=np.zeros((len(idx),N),int)
        r=idx.copy()
        for j in range(1,N): e[:,j]=r%q; r//=q
        lam=np.fft.fft(z[e],axis=1)
        tot+=int(np.sum(np.all(np.abs(np.abs(lam)**2-N)<1e-6,axis=1)))
    return tot
qs=[2,3,4,5,6,7,8]
print("N  "+"  ".join(f"q={q}" for q in qs))
for N in range(2,11):
    row=[]
    for q in qs:
        row.append(str(count(N,q)) if q**(N-1)<=3*10**7 else "-")
    print(N, " ".join(row))
