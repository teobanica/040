# Dimensions of the spaces P_k^H of fixed vectors of the Jones transfer matrices
# (T_k)_{i,j} = tr(P_{i1j1}...P_{ikjk}), with P_ij the projection on H_i/H_j, for some
# circulant complex Hadamard matrices H, at k=1,2,3,4. Wildness means dims = Catalan numbers.
import numpy as np, itertools, sys
def circ(x): N=len(x); return np.array([[x[(j-i)%N] for j in range(N)] for i in range(N)])
def dims(H,kmax):
    N=len(H); U=np.array([[H[i]/H[j]/np.sqrt(N) for j in range(N)] for i in range(N)])  # unit vectors u_ij
    G=np.einsum('abk,cdk->abcd',np.conj(U),U)            # G[a,b,c,d] = <u_cd,u_ab> = sum conj(u_ab) u_cd
    out=[]
    for k in range(1,kmax+1):
        idx=list(itertools.product(range(N),repeat=k)); M=len(idx)
        T=np.zeros((M,M),complex)
        for r,I in enumerate(idx):
            for c,J in enumerate(idx):
                # Tr(P1...Pk) = <u_k|u_1> prod <u_l|u_{l+1}>, normalized by 1/N
                v=G[I[-1],J[-1],I[0],J[0]] if k>1 else 1.0
                for l in range(k-1): v*=G[I[l],J[l],I[l+1],J[l+1]]
                T[r,c]=v/N if k>1 else 1.0/N
        s=np.linalg.svd(T-np.eye(M),compute_uv=False)
        out.append(int(np.sum(s<1e-8)))
    return out
N=6; w=np.exp(2j*np.pi/N)
A=(1-np.sqrt(3)+1j*np.sqrt(2*np.sqrt(3)))/2
ex={'F_6 (chirp)':np.exp(1j*np.pi*np.arange(6)**2/6),
    'BF_6':np.array([1,1j*A,-A,-1j,-np.conj(A),1j*np.conj(A)]),
    'order 4, a=e^{0.7i}':np.array([1,np.exp(.7j),-1,np.exp(.7j)]),
    'F_5 (chirp)':np.exp(2j*np.pi*np.arange(5)**2/5)}
kmax=int(sys.argv[1]) if len(sys.argv)>1 else 3
for name,x in ex.items(): print(name, dims(circ(x),kmax if len(x)<6 else min(kmax,4)))
