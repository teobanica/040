# Tests whether the non-global circulant local maximizers found by ahmcheck.py are local
# maximizers of the 1-norm on the whole unitary group U_N: Hessian of A -> ||U exp(iA)||_1
# over the Hermitian matrices A, by finite differences, which must be negative except on the
# 2N-1 directions coming from multiplying by diagonal unitaries. Usage: python3 ahmfull.py N
import sys, numpy as np
N=int(sys.argv[1]); w=np.exp(2j*np.pi/N)
G=w**(-np.outer(np.arange(N),np.arange(N)))/N
X=np.load(f'ahm-{N}.npy')
def herm_basis(N):
    B=[]
    for i in range(N):
        E=np.zeros((N,N),complex); E[i,i]=1; B.append(E)
    for i in range(N):
        for j in range(i+1,N):
            E=np.zeros((N,N),complex); E[i,j]=E[j,i]=1/np.sqrt(2); B.append(E)
            E=np.zeros((N,N),complex); E[i,j]=1j/np.sqrt(2); E[j,i]=-1j/np.sqrt(2); B.append(E)
    return B
B=herm_basis(N)
def expi(A):
    ev,V=np.linalg.eigh(A); return (V*np.exp(1j*ev))@V.conj().T
for x in X:
    u=G@np.exp(1j*x); U=np.array([[u[(j-i)%N] for j in range(N)] for i in range(N)])
    if np.sum(np.abs(U))>N*np.sqrt(N)-1e-6: continue
    f=lambda A: np.sum(np.abs(U@expi(A)))
    h=1e-4; M=len(B); f0=f(0*B[0]); Hs=np.zeros((M,M))
    fp=[f(h*b) for b in B]; fm=[f(-h*b) for b in B]
    for a in range(M):
        Hs[a,a]=(fp[a]-2*f0+fm[a])/h**2
        for b in range(a+1,M):
            Hs[a,b]=Hs[b,a]=(f(h*(B[a]+B[b]))-fp[a]-fp[b]+f0)/h**2   # f(a+b)-f(a)-f(b)+f(0)
    ev=np.linalg.eigvalsh(Hs)
    grad=max(abs((fp[a]-fm[a])/(2*h)) for a in range(M))
    print(f"N={N} ||U||_1={f0:.8f} (N sqrt N={N*np.sqrt(N):.8f}) |grad|max={grad:.1e}")
    flat=int(np.sum(np.abs(ev)<1e-3)); pos=int(np.sum(ev>=1e-3))
    neg=ev[ev<=-1e-3]
    print(f"  Hessian: {pos} positive, {flat} flat (expected {2*N-1}), {len(neg)} negative, the largest negative one being {neg.max():.4f}")
    print("  local maximizer on U_N" if pos==0 and flat==2*N-1 else "  not a local maximizer on U_N")
