# Checks the 2-valued circulant complex Hadamard matrices h = 1 + (z-1) chi_D
# coming from cyclic difference sets D with parameters (4n-1,2n-1,n-1),
# with |z-1|^2 = (4n-1)/n: Paley (quadratic residues), Singer (m-sequences),
# twin primes. Prints the order and the largest deviation |HH^*-N|.
import numpy as np
def paley(p): return sorted({x*x%p for x in range(1,p)})
def singer(m,poly):
    # m-sequence of period 2^m-1 from a primitive polynomial, D = positions of 1
    N=2**m-1; st=[1]+[0]*(m-1); seq=[]
    for _ in range(N):
        seq.append(st[-1]); b=0
        for t in poly: b^=st[t-1]
        st=[b]+st[:-1]
    return [i for i in range(N) if seq[i]==1]
def twin(p):
    q=p+2; N=p*q
    chi=lambda a,r: 0 if a%r==0 else (1 if pow(a,(r-1)//2,r)==1 else -1)
    return [x for x in range(N) if x%q==0 or (chi(x,p)*chi(x,q)==1)]
def check(N,D):
    k=len(D); lam=(k*(k-1))//(N-1); n=k-lam
    if 2*k>N: D=[x for x in range(N) if x not in D]; k=N-k; lam=(k*(k-1))//(N-1); n=k-lam
    e2=N/n; th=np.arccos(1-e2/2); z=np.exp(1j*th)
    h=np.ones(N,complex); h[D]=z
    H=np.array([[h[(j-i)%N] for j in range(N)] for i in range(N)])
    print(N,(N,k,lam),round(th/np.pi,6),'pi',np.abs(H@H.conj().T-N*np.eye(N)).max())
for p in (3,7,11,19,23,31,43): check(p,paley(p))
check(15,singer(4,(1,4))); check(31,singer(5,(2,5))); check(63,singer(6,(1,6)))
check(35,twin(5)); check(143,twin(11))
