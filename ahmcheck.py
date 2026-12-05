# Finds and certifies numerically the non-global local maximizers of f(phi)=sum_t|u_t| on the
# circulant unitaries (see ahmcirc.py): Newton refinement of the critical point, with phi_0=0
# fixed, then the eigenvalues of the Hessian. Usage: python3 ahmcheck.py N starts
import sys, numpy as np
from scipy.optimize import minimize
N=int(sys.argv[1]); S=int(sys.argv[2]); w=np.exp(2j*np.pi/N)
G=w**(-np.outer(np.arange(N),np.arange(N)))/N
def fg(phi):
    u=G@np.exp(1j*phi); a=np.abs(u)
    return a.sum(), np.real(np.conj(u/a)@(G*(1j*np.exp(1j*phi))[None,:]))
def hess(phi,e=1e-5):
    return np.array([(fg(phi+e*np.eye(N)[i])[1]-fg(phi-e*np.eye(N)[i])[1])/(2*e) for i in range(N)])
rng=np.random.default_rng(7); found=[]
for s in range(S):
    r=minimize(lambda p:(-fg(p)[0],-fg(p)[1]),2*np.pi*rng.random(N),jac=True,method='L-BFGS-B',options={'maxiter':5000,'gtol':1e-12})
    x=r.x-r.x[0]
    if fg(x)[0]>np.sqrt(N)-1e-4: continue
    for it in range(30):                       # Newton on the gradient, phi_0 fixed
        g=fg(x)[1]; H=hess(x)
        d=np.linalg.solve(H[1:,1:],g[1:]); x[1:]-=d
    v,g=fg(x); ev=np.linalg.eigvalsh(hess(x)[1:,1:]); umin=np.min(np.abs(G@np.exp(1j*x)))
    if np.max(np.abs(g))<1e-10 and all(abs(v-f[0])>1e-8 for f in found):
        found.append((v,np.max(ev),umin,x.copy()))
        print(f"N={N} value {v:.10f} sqrt(N) {np.sqrt(N):.10f} grad {np.max(np.abs(g)):.1e} max Hessian eigenvalue {np.max(ev):.4f} min|u| {umin:.4f}")
np.save(f'ahm-{N}.npy',np.array([f[3] for f in found]))
print(N,"non-global local maxima found:",sum(1 for f in found if f[1]<0))
