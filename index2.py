# Bjorck matrices of simple index 2: x_0=1, x=a on the squares, x=b on the non-squares
# modulo p. Checks the classification: for p=1(4), b=conj(a) with Re(a)=1/(1+sqrt p) or
# -1/(sqrt p-1); for p=3(4), the 2-valued matrices coming from the Paley difference sets.
import numpy as np
def isprime(n): return n>1 and all(n%d for d in range(2,int(n**.5)+1))
def row(p,a,b):
    Q={(t*t)%p for t in range(1,p)}
    return np.array([1]+[a if t in Q else b for t in range(1,p)])
def hadamard(x):
    p=len(x); lam=np.fft.fft(x); return np.max(np.abs(np.abs(lam)**2-p))<1e-9
for p in [p for p in range(5,48) if isprime(p)]:
    sols=[]
    # scan a on a fine grid, solve for b by Newton, to find all solutions
    for a0 in np.exp(2j*np.pi*np.arange(240)/240):
        for b0 in np.exp(2j*np.pi*np.arange(0,240,40)/240):
            th=np.array([np.angle(a0),np.angle(b0)])
            for it in range(25):
                a,b=np.exp(1j*th); x=row(p,a,b); f=np.abs(np.fft.fft(x))**2-p
                eps=1e-7; J=[]
                for i in range(2):
                    d=th.copy(); d[i]+=eps; x2=row(p,*np.exp(1j*d)); J.append((np.abs(np.fft.fft(x2))**2-p-f)/eps)
                th=th-np.linalg.lstsq(np.array(J).T,f,rcond=None)[0]
            a,b=np.exp(1j*th)
            if hadamard(row(p,a,b)) and all(abs(a-s[0])+abs(b-s[1])>1e-6 for s in sols): sols.append((a,b))
    if p%4==1:
        ok=all(abs(b-np.conj(a))<1e-8 and min(abs(a.real-1/(1+p**.5)),abs(a.real+1/(p**.5-1)))<1e-8 for a,b in sols)
    else:
        ok=all(abs(a-1)<1e-8 or abs(b-1)<1e-8 for a,b in sols)
    print(p, p%4, len(sols), "agrees with the classification" if ok and len(sols)==4 else "MISMATCH")
