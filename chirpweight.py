# Contributions of the chirps x_t=w^(at^2+bt), p odd prime, to the weighted count
# C_p = sum_x det(J_x^t J_x)^(-1/2) of section 4. Part 1 compares, for p<=31, the direct
# computation with the formula sqrt(p)/prod_s 2p|sin(2 pi a s^2/p)| = p^(1/2-p) eps_a, and with
# the totals (p-1)p^(3/2-p) at p=3(4), and (p-1)p^(3/2-p)(eps^2h+eps^-2h)/2 at p=1(4).
# Part 2 checks that P_-/P_+, the ratio of the products of sin(pi r/p) over the non-squares and
# the squares, is eps^(2h), with eps the fundamental unit and h the class number of Q(sqrt p).
# Usage: python3 chirpweight.py
import numpy as np, math
def jac(x):
    N=len(x); w=np.exp(2j*np.pi/N); F=w**np.outer(np.arange(N),np.arange(N))
    lam=F@x
    return 2*np.real(np.conj(lam)[:,None]*1j*F[:,1:]*x[None,1:])
def fund_unit(p):     # fundamental unit of Q(sqrt p), p=1(4), from the continued fraction of (1+sqrt p)/2
    P,Q=1,2; h0,h1,k0,k1=1,0,0,1; r=math.isqrt(p)
    while True:
        a=(P+r)//Q; h0,h1=a*h0+h1,h0; k0,k1=a*k0+k1,k0
        if abs((2*h0-k0)**2-p*k0**2)==4: return (2*h0-k0+k0*math.sqrt(p))/2
        P=a*Q-P; Q=(p-P*P)//Q
def squares(p): return {r*r%p for r in range(1,p)}
print("Part 1: p, total chirp contribution to C_p, direct and by the formula")
for p in [5,7,11,13,17,19,23,29,31]:
    w=np.exp(2j*np.pi/p); direct=0.0
    for a in range(1,p):
        for b in range(p):
            x=w**((a*np.arange(p)**2+b*np.arange(p))%p)
            direct+=1/np.prod(np.linalg.svd(jac(x),compute_uv=False))
    if p%4==3: formula=(p-1)*p**(1.5-p)
    else:
        e=fund_unit(p); Q=squares(p)
        L=sum(math.log(math.sin(math.pi*r/p))*(-1 if r in Q else 1) for r in range(1,p))
        h=round(L/(2*math.log(e))); formula=(p-1)*p**(1.5-p)*(e**(2*h)+e**(-2*h))/2
    print(f"p={p:2d}  direct {direct:.10e}  formula {formula:.10e}  relative difference {abs(direct-formula)/formula:.1e}")
print("Part 2: p=1(4), fundamental unit eps, and log(P_-/P_+)/log(eps^2), which is the class number h")
for p in [q for q in range(5,410,4) if all(q%d for d in range(2,int(q**0.5)+1))]:
    e=fund_unit(p); Q=squares(p)
    L=sum(math.log(math.sin(math.pi*r/p))*(-1 if r in Q else 1) for r in range(1,p))
    r=L/(2*math.log(e))
    if abs(r-1)>1e-9: print(f"p={p}  eps={e:.6e}  log(P_-/P_+)/log(eps^2)={r:.9f}")
print("all the other primes p=1(4) below 410 give the value 1")
