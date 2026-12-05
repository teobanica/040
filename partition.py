# Ground states of the circulant spin chain Phi(x)=sum_k |x^_k|^4-N^3 on T^{N-1}, x_0=1.
# Part 1: from the unimodular roots (unimodular-N.npy), computes the Jacobian J of
# theta -> (|x^_k|^2)_k, its smallest singular value, and C_N = sum det(J^tJ)^(-1/2),
# so that (4 pi beta)^((N-1)/2) Z_N(beta) -> C_N. Part 2: checks the Laplace asymptotics
# by computing Z_N(beta) with the trapezoid rule on a grid, at N=3,4,5.
import numpy as np
def jac(x):
    N=len(x); w=np.exp(2j*np.pi/N); F=w**np.outer(np.arange(N),np.arange(N))
    lam=F@x
    return 2*np.real(np.conj(lam)[:,None]*1j*F[:,1:]*x[None,1:])     # N x (N-1)
def refine(x):
    N=len(x); w=np.exp(2j*np.pi/N); F=w**np.outer(np.arange(N),np.arange(N)); th=np.angle(x[1:])
    for it in range(8):
        x=np.r_[1,np.exp(1j*th)]; f=np.abs(F@x)**2-N
        th=th-np.linalg.lstsq(jac(x),f,rcond=None)[0]
    return np.r_[1,np.exp(1j*th)]
print("N   roots   min sing. value   C_N")
C={}
for N in [2,3,5,6,7,10,11]:
    X=np.load(f'unimodular-{N}.npy'); tot=0; smin=1e9
    for x in X:
        x=refine(x); J=jac(x); s=np.linalg.svd(J,compute_uv=False)
        smin=min(smin,s[-1]); tot+=1/np.prod(s)
    C[N]=tot
    print(f"{N:2d} {len(X):7d}   {smin:.4f}   {tot:.6e}")
def Z(N,beta,M):
    # trapezoid rule on an M^(N-1) grid, in chunks over the first coordinate
    w=np.exp(2j*np.pi/N); F=w**np.outer(np.arange(N),np.arange(N)); t=2*np.pi*np.arange(M)/M
    grids=np.meshgrid(*([t]*(N-2)),indexing='ij'); rest=np.stack([g.ravel() for g in grids],1)
    tot=np.zeros(len(beta))
    for a in t:
        th=np.c_[np.full(len(rest),a),rest]; x=np.c_[np.ones(len(rest)),np.exp(1j*th)]
        phi=np.sum(np.abs(x@F.T)**4,1)-N**3
        tot+=np.array([np.sum(np.exp(-b*phi)) for b in beta])
    return tot/M**(N-1)
for N,M,beta in [(3,1200,[1,4,16,64]),(4,160,[0.25,1,4,16]),(5,72,[0.25,0.5,1,2])]:
    z=Z(N,np.array(beta,float),M)
    print("N =",N, " grid",M)
    for b,v in zip(beta,z):
        line=f"  beta={b:6.2f}  Z={v:.6e}  beta^((N-1)/2) Z={v*b**((N-1)/2):.6e}"
        if N in C: line+=f"  ratio to Laplace={v*(4*np.pi*b)**((N-1)/2)/C[N]:.5f}"
        print(line)
