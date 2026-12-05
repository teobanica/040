# Barker sequences: sign sequences whose aperiodic autocorrelations C_k, k>0, are in
# {-1,0,1}. Exhaustive search up to length 20, normalized by a_0=a_1=1, counted up to the
# symmetries a_i -> -a_i, reversal, and a_i -> (-1)^i a_i.
import numpy as np, itertools
def C(a): n=len(a); return [int(np.dot(a[:n-k],a[k:])) for k in range(1,n)]
for n in range(2,21):
    found=set()
    for bits in itertools.product([1,-1],repeat=n-2):
        a=np.array((1,1)+bits)
        if max(abs(c) for c in C(a))<=1:
            alt=a*(-1)**np.arange(n)
            cl=[tuple(v) for v in [a,-a,a[::-1],-a[::-1],alt,-alt,alt[::-1],-alt[::-1]]]
            found.add(min(cl))
    if found: print(n, ["".join('+' if x>0 else '-' for x in f) for f in sorted(found)])
