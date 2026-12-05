# Real circulant almost Hadamard matrices from cyclic difference sets, and their twists.
# For a (N,k,lambda) difference set D with k<N/2 and order n=k-lambda, U+ is the circulant
# orthogonal matrix of Theorem 11.3, and U- = U+ - 2P, with P the projection onto the constant
# vector, which flips the eigenvalue 1 at k=0 into -1 and keeps the sign matrix S. A matrix
# U in O_N with nonzero entries is a local maximizer of the 1-norm precisely when X=S^tU is
# symmetric and the sum of its 2 smallest eigenvalues is >= 0. The program computes these
# eigenvalues, and checks the answer by computing the Hessian of A -> ||U exp(A)||_1 on the
# antisymmetric matrices, by finite differences. Usage: python3 ahmtwist.py
import numpy as np
from scipy.linalg import expm
def circ(r): N=len(r); return np.array([[r[(j-i)%N] for j in range(N)] for i in range(N)])
def paley(p): return sorted({(t*t)%p for t in range(1,p)})
sets=[("Fano {1,2,4}",7,[1,2,4]),("squares mod 11",11,paley(11)),("{0,1,3,9} mod 13",13,[0,1,3,9]),
      ("Singer (15,7,3)",15,[0,1,2,4,5,8,10]),("squares mod 19",19,paley(19)),("{0,1,3,8,12,18} mod 31",31,[0,1,3,8,12,18])]
for name,N,D in sets:
    k=len(D); lam=k*(k-1)//(N-1); n=k-lam
    chi=np.zeros(N); chi[D]=1
    up=np.where(chi==1,(1-(N-k)/np.sqrt(n))/N,(1+k/np.sqrt(n))/N); Up=circ(up)
    Um=Up-2*np.ones((N,N))/N
    for lab,U in [("U+",Up),("U-",Um)]:
        S=np.sign(U); X=S.T@U
        ev=np.sort(np.linalg.eigvalsh((X+X.T)/2)); sym=np.abs(X-X.T).max()
        orth=np.abs(U@U.T-np.eye(N)).max(); same=np.array_equal(np.sign(Um),np.sign(Up))
        # Hessian of A -> ||U e^A||_1 over the antisymmetric matrices
        B=[]
        for i in range(N):
            for j in range(i+1,N):
                A=np.zeros((N,N)); A[i,j],A[j,i]=1/np.sqrt(2),-1/np.sqrt(2); B.append(A)
        f=lambda A: np.abs(U@expm(A)).sum(); h=1e-4; f0=f(0*B[0]); M=len(B)
        fp=[f(h*b) for b in B]; H=np.zeros((M,M))
        for a in range(M):
            H[a,a]=(fp[a]-2*f0+f(-h*B[a]))/h**2
            for b in range(a+1,M): H[a,b]=H[b,a]=(f(h*(B[a]+B[b]))-fp[a]-fp[b]+f0)/h**2
        hmax=np.linalg.eigvalsh(H).max()
        print(f"{name:24s} {lab}: orth {orth:.0e} same signs {same} X sym {sym:.0e} "
              f"mu1+mu2={ev[0]+ev[1]:+.4f} ||U||_1={np.abs(U).sum():.6f} max Hessian eigenvalue {hmax:+.4f}")
