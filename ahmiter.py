# The phase-polar iteration s -> s' on the circulant chains (Theorem D, PeCAN algorithm):
# s' is the phase vector of the first row of Pol(S). Checks that the energy Tr|S|=sum_k|s^_k|
# increases, runs the iteration from random starts, and classifies the limits: circulant
# complex Hadamard matrices (energy N sqrt N), or other fixed points, which are then circulant
# critical points of the 1-norm on U_N. Writes the deficits 1-Tr|S|/N sqrt N along the iteration,
# at N=12, during 400 iterations, for 8 starts converging to Hadamard matrices and 2 other ones, to ahmiter.txt.
# Usage: python3 ahmiter.py Nmax starts
import sys, numpy as np
Nmax=int(sys.argv[1]); S=int(sys.argv[2]); rng=np.random.default_rng(11)
def step(s):
    f=np.fft.fft(s); g=np.fft.ifft(f/np.abs(f)); return g/np.abs(g), np.abs(f).sum(), g
curves=[]
for N in range(2,Nmax+1):
    top=N*np.sqrt(N); had=0; other={}; bad=0
    for r in range(S):
        s=np.exp(2j*np.pi*rng.random(N)); E=[]
        conv=False
        for it in range(20000):
            s2,e,g=step(s); E.append(e)
            if len(E)>1 and e<E[-2]-1e-9: bad+=1
            if np.max(np.abs(s2-s))<1e-13: conv=True; break
            s=s2
        if N==12: curves.append((abs(e-top)<1e-6*top,E[:400]))
        if e>top*(1-1e-6): had+=1
        else:
            # criticality of U=Pol(S) on U_N: with S' its phase matrix, conj(s'^_k)psi_k must be real
            f=np.fft.fft(s2); psi=np.fft.fft(g)
            k=round(e,6); cr=np.max(np.abs(np.imag(np.conj(f)*psi)))/np.max(np.abs(f))
            v=other.setdefault(k,[0,0,0]); v[0]+=1; v[1]=max(v[1],cr); v[2]+=conv
    print(f"N={N} starts {S} Hadamard {had} other {sum(v[0] for v in other.values())} decreases {bad}",
           " ".join(f"[ratio {k/top:.6f} x{v[0]} converged {v[2]} crit {v[1]:.0e}]" for k,v in sorted(other.items())))
curves=[c for c in curves if c[0]][:8]+[c for c in curves if not c[0]][:2]
with open('ahmiter.txt','w') as fh:
    for h,E in curves: fh.write(" ".join(f"{1-e/(12*np.sqrt(12)):.3e}" for e in E)+"\n")
