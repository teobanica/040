# Williamson matrices: 4 symmetric circulant sign matrices A,B,C,D of odd order n with
# A^2+B^2+C^2+D^2=4nI. In Fourier terms, with eigenvalues a_k,b_k,c_k,d_k (real, since the
# matrices are symmetric), the condition is a_k^2+b_k^2+c_k^2+d_k^2=4n for any k. The search
# normalizes the first entries to 1, and matches the pairs (A,B) against the pairs (C,D),
# via the vectors (a_k^2+b_k^2)_k, for k=0,...,(n-1)/2. For each odd n<=nmax, prints the number
# of solutions with first rows in increasing order, and checks that the Williamson array of
# the first one is a Hadamard matrix of order 4n. Writes the first solution at n=7 to williamson.txt.
# Usage: python3 williamson.py nmax
import sys, itertools, numpy as np
nmax=int(sys.argv[1])
def rows(n):
    m=(n-1)//2; out=[]
    for bits in itertools.product([1,-1],repeat=m):
        r=np.ones(n,dtype=int); r[1:m+1]=bits; r[n-m:]=bits[::-1]; out.append(r)
    return out
def circ(r): n=len(r); return np.array([[r[(j-i)%n] for j in range(n)] for i in range(n)])
for n in range(1,nmax+1,2):
    R=rows(n); m=(n-1)//2
    E=np.array([np.real(np.fft.fft(r))[:m+1] for r in R])          # real eigenvalues
    S=E**2; key=lambda v: tuple(np.round(v,6))
    pairs={}
    for i in range(len(R)):
        for j in range(i,len(R)):
            pairs.setdefault(key(S[i]+S[j]),[]).append((i,j))
    sols=[]
    for k1,P in pairs.items():
        Q=pairs.get(key(4*n-np.array(k1)))
        if Q is None: continue
        for (i,j) in P:
            for (k,l) in Q:
                if j<=k: sols.append((i,j,k,l))
    if sols:
        i,j,k,l=sols[0]; A,B,C,D=[circ(R[t]) for t in (i,j,k,l)]
        H=np.block([[A,B,C,D],[-B,A,-D,C],[-C,D,A,-B],[-D,-C,B,A]])
        ok=np.array_equal(H@H.T,4*n*np.eye(4*n,dtype=int))
        sums=[int(R[t].sum()) for t in (i,j,k,l)]
        print(f"n={n}: {len(sols)} solutions, row sums of the first one {sums}, Williamson array Hadamard: {ok}",flush=True)
        if n==7:
            with open('williamson.txt','w') as fh:
                for t in (i,j,k,l): fh.write(" ".join(str(x) for x in R[t])+"\n")
    else: print(f"n={n}: no solutions",flush=True)
