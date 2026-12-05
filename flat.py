# Flatness of the chirps on the whole unit circle, and merit factors of Legendre sequences.
# (1) For the chirp h_t=exp(pi i t^2/N), the polynomial P(z)=sum_t h_t z^t has |P|=sqrt N at the
# N-th roots of unity, by Proposition 1.3; we compute min and max of |P|/sqrt N on the circle.
# Writes |P(e^{i theta})|/sqrt N at N=32 to flat.txt, for the figure.
# (2) Merit factor F=n^2/(2 sum_{k>0} C_k^2) of the Legendre sequences of prime length p,
# rotated by about p/4, which tends to 6 (Hoholdt-Jensen).
import numpy as np
def chirp(N): t=np.arange(N); return np.exp(1j*np.pi*t**2/N)
def modulus(h,M):                      # |P| on M equally spaced points of the circle
    return np.abs(np.fft.fft(h,M))
for N in [16,32,64,128,256,512,1024]:
    v=modulus(chirp(N),64*N)/np.sqrt(N)
    print(f"N={N}: min |P|/sqrt N = {v.min():.4f}, max = {v.max():.4f}, at the N-th roots: {np.abs(modulus(chirp(N),N)/np.sqrt(N)-1).max():.1e}")
v=modulus(chirp(32),32*64)/np.sqrt(32)
np.savetxt('flat.txt',v[:32*64+1] if len(v)>32*64 else np.append(v,v[0]),fmt='%.5f')
def legendre(p):
    s=np.ones(p); sq=set((x*x)%p for x in range(1,p))
    for t in range(1,p): s[t]=1 if t in sq else -1
    return s
def merit(a):
    n=len(a); C=np.correlate(a,a,'full')[n:]; return n*n/(2*(C**2).sum())
for p in [101,1009,4001,10007]:
    a=np.roll(legendre(p),-(p//4)); print(f"p={p}: merit factor of the rotated Legendre sequence {merit(a):.4f}")
