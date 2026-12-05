# Group-developed Hadamard matrices over the abelian groups G of order 36: sign functions f on G
# with |f^(chi)|^2=36 for any character chi, that is, Menon difference sets. Local search by
# simulated annealing on the energy Phi(f)=sum_chi(|f^(chi)|^2-36)^2, from random starts.
# Writes the solution found over Z_6xZ_6 to menon.txt.
# Usage: python3 menon.py runs
import sys, numpy as np
runs=int(sys.argv[1]); rng=np.random.default_rng(1)
def energy(f): return ((np.abs(np.fft.fftn(f))**2-f.size)**2).sum()
for shape in [(36,),(2,18),(3,12),(6,6)]:
    found=None
    for r in range(runs):
        f=rng.choice([-1,1],size=shape); e=energy(f); T=2000.0
        for it in range(40000):
            idx=tuple(rng.integers(0,s) for s in shape); f[idx]*=-1; e2=energy(f)
            if e2<=e or rng.random()<np.exp((e-e2)/T): e=e2
            else: f[idx]*=-1
            T*=0.9997
            if e==0: break
        if e==0: found=f.copy(); break
    name="x".join(f"Z_{s}" for s in shape)
    if found is not None:
        H=np.array([[found[tuple((np.array(np.unravel_index(j,shape))-np.array(np.unravel_index(i,shape)))%np.array(shape))] for j in range(36)] for i in range(36)])
        if shape==(6,6): np.savetxt('menon.txt',found,fmt='%d')
        print(f"{name}: found after {r+1} runs, row sum {found.sum()}, Hadamard: {np.array_equal(H@H.T,36*np.eye(36,dtype=int))}")
    else: print(f"{name}: not found in {runs} runs")
