# Real circulant almost Hadamard matrices from cyclic difference sets D, with parameters (N,k,lambda),
# order n=k-lambda and k<N/2: the circulant U with first row x on D and y outside, where
# x=(1-(N-k)/sqrt n)/N and y=(1+k/sqrt n)/N. Checks that U is orthogonal, that SU^t is positive
# definite, S being the sign matrix (the almost Hadamard criterion), and the formula
# ||U||_1=2k(N-k)/sqrt n+N-2k, and prints the ratio ||U||_1/N sqrt N. Also checks K_N and L_N.
import itertools, numpy as np
def paley(p): return sorted({x*x%p for x in range(1,p)})
def singer(m,poly):
    N=2**m-1; st=[1]+[0]*(m-1); seq=[]
    for _ in range(N):
        seq.append(st[-1]); b=0
        for t in poly: b^=st[t-1]
        st=[b]+st[:-1]
    return [i for i in range(N) if seq[i]==0]
def twin(p):
    q=p+2; N=p*q
    chi=lambda a,r: 0 if a%r==0 else (1 if pow(a,(r-1)//2,r)==1 else -1)
    return [x for x in range(N) if x%q==0 or (chi(x,p)*chi(x,q)==1)]
def planar(q):
    N=q*q+q+1
    for rest in itertools.combinations(range(2,N),q-1):
        D=(0,1)+rest
        if len({(a-b)%N for a in D for b in D if a!=b})==N-1: return list(D)
def circ(r): N=len(r); return np.array([[r[(j-i)%N] for j in range(N)] for i in range(N)])
def check(name,N,D):
    k=len(D)
    if 2*k>N: D=[x for x in range(N) if x not in D]; k=len(D)
    lam=k*(k-1)//(N-1); n=k-lam
    assert len({(a-b)%N for a in D for b in D if a!=b})==N-1 and all(sum(1 for a in D for b in D if (a-b)%N==t)==lam for t in range(1,N))
    x=(1-(N-k)/np.sqrt(n))/N; y=(1+k/np.sqrt(n))/N
    u=np.full(N,y); u[D]=x; U=circ(u); S=np.sign(U)
    orth=np.abs(U@U.T-np.eye(N)).max(); mineig=np.linalg.eigvalsh((S@U.T+U@S.T)/2).min()
    one=np.abs(U).sum(); formula=2*k*(N-k)/np.sqrt(n)+N-2*k
    print(f"{name:10s} N={N:3d} (k,lambda,n)=({k},{lam},{n}): orthogonal {orth:.0e}, min eig SU^t {mineig:.4f}, ||U||_1={one:.4f} (formula {formula:.4f}), ratio {one/N**1.5:.4f}")
for p in (7,11,19,23,31,43,47,59,67,71,79,83): check("Paley",p,paley(p))
for q in (2,3,4,5): check("planar",q*q+q+1,planar(q))
check("Singer",15,singer(4,(1,4))); check("Singer",31,singer(5,(2,5))); check("Singer",63,singer(6,(1,6)))
check("twin",35,twin(5)); check("twin",143,twin(11))
for N in range(3,12):
    K=2*np.ones((N,N))/N-np.eye(N); S=np.sign(K)
    print(f"K_{N}: min eig SU^t {np.linalg.eigvalsh(S@K.T).min():.4f}, ||U||_1={np.abs(K).sum():.4f} = 3N-4")
for N in (3,5,7,9,11,13):
    t=np.arange(N); u=(-1.0)**t/(N*np.cos(np.pi*t/N)); U=circ(u); S=np.sign(U)
    print(f"L_{N}: orthogonal {np.abs(U@U.T-np.eye(N)).max():.0e}, min eig SU^t {np.linalg.eigvalsh((S@U.T+U@S.T)/2).min():.4f}, ||U||_1={np.abs(U).sum():.4f}")
