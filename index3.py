# Bjorck matrices of simple index 3: for p=1(3) prime, the circulant complex Hadamard
# matrices of order p with x_0=1 and x constant on the 3 cosets of the cubic residues.
# The eigenvalues are constant on these cosets, so the equations are |lambda_C|^2=p for the
# 3 cosets C, in 3 unknown phases. Counts the solutions by Newton's method, random starts.
import numpy as np
def isprime(n): return n>1 and all(n%d for d in range(2,int(n**.5)+1))
def gen(p):
    for g in range(2,p):
        if all(pow(g,(p-1)//q,p)!=1 for q in range(2,p) if (p-1)%q==0 and isprime(q)): return g
rng=np.random.default_rng(3)
print(" p   unimodular solutions   2-valued ones")
for p in [p for p in range(7,110) if isprime(p) and p%3==1]:
    g=gen(p); cls=np.zeros(p,int); 
    for i in range(p-1): cls[pow(g,i,p)]=i%3
    w=np.exp(2j*np.pi/p); reps=[pow(g,i,p) for i in range(3)]
    M=np.array([[np.sum(w**(k*np.arange(1,p))*(cls[1:]==c)) for c in range(3)] for k in reps])  # Gauss periods
    def lam(th): return 1+M@np.exp(1j*th)
    sols=[]
    for s in range(400):
        th=2*np.pi*rng.random(3)
        for it in range(50):
            L=lam(th); f=np.abs(L)**2-p
            J=2*np.real(np.conj(L)[:,None]*M*1j*np.exp(1j*th)[None,:])
            try: th=th-np.linalg.solve(J,f)
            except np.linalg.LinAlgError: break
        if np.max(np.abs(np.abs(lam(th))**2-p))<1e-10:
            z=np.exp(1j*th)
            if all(np.max(np.abs(z-y))>1e-6 for y in sols): sols.append(z)
    two=sum(1 for z in sols if len({tuple(np.round([1,*z],6))})==0 or len(set(np.round(np.r_[1,z],6)))==2)
    print(f"{p:3d}   {len(sols):3d}   {two}")
