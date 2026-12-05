# The p-norm energies on the torus, E_p(x)=(F_p(x)-N^{1+p/2})/(p(p-2)), with F_p(x)=sum_k|x^_k|^p,
# and E_2(x)=(sum_k|x^_k|^2 log|x^_k| - N^2 log(N)/2)/2, the entropy case. For a circulant unitary U
# with eigenvalue vector x we have E_1(x)=N sqrt N-||U||_1, and E_4=Phi/8, with Phi from section 4.
# The values are given in the units of Phi, R=E_p/c_p, with c_p=N^{p/2-2}/8.
# Usage: python3 pnorm.py table starts  -> spurious local minima of E_p, p=1,2,3,4, N<=16, on T^N/T
#                                          (x_0=1), from random starts: a point is accepted when
#                                          R>0.01, |grad R|<1e-5, smallest Hessian eigenvalue of R
#                                          >1e-6, values merged at relative distance <1e-4
#        python3 pnorm.py path N        -> continuation in p of a spurious minimum, writes pnorm-N.txt
#        python3 pnorm.py branches      -> continuation in p, from p=1 to p=4 with step 0.01, of all
#                                          the spurious local minima of E_1 stored in ahm-N.npy,
#                                          N=12,14,15,16, writes pnorm-branches.txt
#        python3 pnorm.py iter          -> the iteration U -> Pol(W) of Theorem D, for 1<=p<2
#        python3 pnorm.py kn            -> second variation of the p-norm on O_8 at K_8/sqrt 8
import sys, numpy as np
from scipy.optimize import minimize
from scipy.linalg import expm
def EG(th,p,N):
    x=np.exp(1j*np.concatenate(([0.0],th))); X=np.fft.fft(x); a=np.abs(X)
    if abs(p-2)<1e-12:
        e=((a**2*np.log(a)).sum()-N**2*np.log(N)/2)/2; g=(2*np.log(a)+1)*X/2
    else:
        e=((a**p).sum()-N**(1+p/2))/(p*(p-2)); g=a**(p-2)*X/(p-2)
    gr=np.real(1j*x*np.conj(N*np.fft.ifft(g)))
    return e, gr[1:]
def hess(th,p,N,h=1e-6):
    return np.array([(EG(th+h*np.eye(N-1)[i],p,N)[1]-EG(th-h*np.eye(N-1)[i],p,N)[1])/(2*h) for i in range(N-1)])
def c(p,N): return N**(p/2-2)/8
def localmin(p,N,rng):
    r=minimize(lambda t:EG(t,p,N),2*np.pi*rng.random(N-1),jac=True,method='L-BFGS-B',options={'maxiter':20000,'gtol':1e-13,'ftol':1e-15})
    R=r.fun/c(p,N)
    ok=R>1e-2 and np.abs(EG(r.x,p,N)[1]).max()/c(p,N)<1e-5 and np.linalg.eigvalsh(hess(r.x,p,N)/c(p,N)).min()>1e-6
    return ok,R,r.x
mode=sys.argv[1]
if mode=="table":
    S=int(sys.argv[2]); rng=np.random.default_rng(3)
    for N in range(3,17):
        out=[]
        for p in [1,2,3,4]:
            vals=[]
            for s in range(S):
                ok,R,x=localmin(p,N,rng)
                if ok and all(abs(R-v)>1e-4*R for v in vals): vals.append(R)
            out.append(f"p={p}: {len(vals)}"+(f" (smallest {min(vals):.4f})" if vals else ""))
        print(f"N={N}  "+"  ".join(out),flush=True)
if mode=="path":
    N=int(sys.argv[2]); rng=np.random.default_rng(5)
    while True:
        ok,R,th=localmin(1.0,N,rng)
        if ok: break
    with open(f"pnorm-{N}.txt","w") as fh:
        for p in np.round(np.arange(1.0,4.001,0.05),2):
            for k in range(30): th=th-np.linalg.solve(hess(th,p,N),EG(th,p,N)[1])
            ev=np.linalg.eigvalsh(hess(th,p,N)/c(p,N)); g=np.abs(EG(th,p,N)[1]).max()/c(p,N)
            fh.write(f"{p:.2f} {EG(th,p,N)[0]/c(p,N):.6f} {ev.min():.6f} {g:.1e}\n")
    print(open(f"pnorm-{N}.txt").read())
if mode=="branches":
    def newton(t,p,N):
        for it in range(50):
            g=EG(t,p,N)[1]
            if np.abs(g).max()<1e-13: return t,True
            t=t-np.linalg.solve(hess(t,p,N),g)
        return t,np.abs(EG(t,p,N)[1]).max()<1e-10
    with open("pnorm-branches.txt","w") as fh:
        for N in [12,14,15,16]:
            for j,row in enumerate(np.load(f"ahm-{N}.npy")):
                t=row[1:]-row[0]
                if np.linalg.eigvalsh(hess(t,1.0,N))[0]<=0: continue     # saddle point, not a minimum
                R1=EG(t,1.0,N)[0]/c(1.0,N); lost=None; emin=1e9
                for k in range(301):
                    p=1+k/100; t,ok=newton(t,p,N)
                    ev=np.linalg.eigvalsh(hess(t,p,N)/c(p,N))[0]; emin=min(emin,ev)
                    if not ok: lost=f"Newton fails at p={p:.2f}, the smallest eigenvalue going to 0 before"; break
                    if ev<=0: lost=f"saddle point from p={p:.2f} on"; break
                line=f"N={N} R(p=1)={R1:.4f}: "+(lost if lost else f"local minimum for all p, R(p=4)={EG(t,4.0,N)[0]/c(4.0,N):.4f}, smallest eigenvalue {emin:.4f}")
                fh.write(line+"\n"); print(line,flush=True)
if mode=="iter":
    rng=np.random.default_rng(7)
    for p in [1.0,1.25,1.5,1.75]:
        dec=0; crit=0; conv=0; tot=0
        for N in range(3,17):
            for s in range(20):
                psi=np.exp(2j*np.pi*rng.random(N)); last=-1; tot+=1
                for it in range(50000):
                    u=np.fft.ifft(psi); v=np.abs(u)**(p-1)*u/np.abs(u); val=(np.abs(u)**p).sum()
                    if val<last-1e-12: dec+=1
                    last=val; f=np.fft.fft(v); new=f/np.abs(f)
                    if np.abs(new-psi).max()<1e-13: break
                    psi=new
                else: continue
                conv+=1; u=np.fft.ifft(psi); v=np.abs(u)**(p-1)*u/np.abs(u)
                crit=max(crit,np.abs(np.imag(np.conj(np.fft.fft(v))*psi)).max()/np.abs(np.fft.fft(v)).max())
        print(f"p={p}: runs {tot}, converged {conv}, decreases {dec}, max |Im(conj(w^_k)psi_k)|/max|w^_k| {crit:.1e}",flush=True)
if mode=="kn":
    N=8; K=2*np.ones((N,N))/N-np.eye(N); A=np.zeros((N,N)); A[0,1],A[1,0]=1,-1; h=1e-3
    for p in [3.0,3.2,3.3,4.0,6.0,9.0,9.9,10.0]:
        f=lambda t:(np.abs(K@expm(t*A))**p).sum()
        print(f"N={N} p={p}: second variation {(f(h)-2*f(0)+f(-h))/h**2:.5f}")
