# Local maximizers of the 1-norm on the circulant unitaries U=F diag(psi) F^*/N, psi in T^N:
# f(phi)=sum_t |u_t|, u_t=(1/N) sum_k psi_k w^(-kt), with max f=sqrt(N) exactly at the
# circulant Hadamard matrices. Random starts + L-BFGS, then a Hessian check, to find the
# local maxima which are not global. Usage: python3 ahmcirc.py Nmax starts
import sys, numpy as np
from scipy.optimize import minimize
Nmax=int(sys.argv[1]); S=int(sys.argv[2])
def setup(N):
    w=np.exp(2j*np.pi/N); G=w**(-np.outer(np.arange(N),np.arange(N)))/N   # u = G psi
    def f(phi):
        u=G@np.exp(1j*phi); a=np.abs(u)
        val=a.sum()
        grad=np.real(np.conj(u/a)@(G*(1j*np.exp(1j*phi))[None,:]))
        return -val,-grad
    return f
print(" N   sqrt(N)   distinct local maximum values of f (with counts)")
for N in range(3,Nmax+1):
    f=setup(N); rng=np.random.default_rng(N); vals=[]
    for s in range(S):
        r=minimize(f,2*np.pi*rng.random(N),jac=True,method='L-BFGS-B',options={'maxiter':5000,'gtol':1e-12})
        x=r.x; v=-r.fun
        # Hessian check by finite differences of the gradient, phase direction removed
        e=1e-6; H=np.array([(f(x+e*np.eye(N)[i])[1]-f(x-e*np.eye(N)[i])[1])/(2*e) for i in range(N)])
        ev=np.linalg.eigvalsh((H+H.T)/2)          # Hessian of -f
        if ev[1]>1e-7 and np.min(np.abs(np.fft.fft(np.exp(1j*x))))>1e-6: vals.append(round(v,8))
    u,c=np.unique(vals,return_counts=True)
    print(f"{N:2d} {np.sqrt(N):9.6f}  "+"  ".join(f"{a:.6f}({b})" for a,b in zip(u[::-1],c[::-1])))
