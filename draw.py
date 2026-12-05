# Computes the TikZ code of the figures of the paper, in the blue/gold palette.
# Usage: python3 draw.py, which writes the files fig-*.tex, to be pasted in the paper.
import numpy as np, itertools
B,G='cblue','cgold'
def P(z): return f"({z.real:.2f},{z.imag:.2f})"
def ang(N,t,r=1.0,c=0j): return c+r*np.exp(2j*np.pi*t/N)
def ring(c,r,N,labels=True,lab=None,fills=None,size=2.2,lr=1.22,ls='black!40'):
    s=[f"\\draw[{ls}] {P(c)} circle[radius={r}];"]
    for t in range(N):
        z=ang(N,t,r,c); f=fills[t] if fills else 'white'
        s.append(f"\\filldraw[draw=black!70,fill={f}] {P(z)} circle[radius={size}pt];")
        if labels: s.append(f"\\node at {P(ang(N,t,r*lr,c))} {{${t if lab is None else lab[t]}$}};")
    return s
def hands(c,r,N,vals,col,L=0.32,start=None):
    s=[]
    for t in range(N):
        z=ang(N,t,r,c); h=vals[t]/abs(vals[t])
        s.append(f"\\draw[{col},line width=1pt] {P(z)}--{P(z+L*h)};")
    return s
def fig(body,caption,label,opts="font=\\small"):
    return "\\begin{figure}[H]\n\\centering\n\\begin{tikzpicture}["+opts+"]\n"+"\n".join(body)+"\n\\end{tikzpicture}\n\\caption{"+caption+"}\\label{fig:"+label+"}\n\\end{figure}\n"
out={}
# 1. chirp at N=7, row and eigenvalues
N=7; w=np.exp(2j*np.pi/N); x=w**(np.arange(N)**2); lam=np.array([np.sum(x*w**(k*np.arange(N))) for k in range(N)])
b=ring(0,1.9,N)+hands(0,1.9,N,x,B)+ring(0,1.0,N,labels=False)+hands(0,1.0,N,lam,G,L=0.28)
out['chirp']=fig(b,"The quadratic chirp $x_t=w^{t^2}$ at $N=7$, drawn as a clock diagram: the hand at the point $t$ of the outer circle points in the direction of $x_t$, and the hand at the point $k$ of the inner circle points in the direction of the eigenvalue $\\lambda_k$, a Gauss sum, of modulus $\\sqrt7$.","chirp")
# 2. BF6 as a gauge field: z_j on the edges, and the closing polygons for k=1,2
A=(1-np.sqrt(3)+1j*np.sqrt(2*np.sqrt(3)))/2
h=np.array([1,1j*A,-A,-1j,-np.conj(A),1j*np.conj(A)]); N=6; z=np.roll(h,-1)/h
b=ring(0,1.7,N,lab=[f"x_{t}" for t in range(N)],lr=1.3)
for j in range(N):
    m=(ang(N,j,1.7)+ang(N,j+1,1.7))/2; u=z[j]/abs(z[j])
    b.append(f"\\draw[{B},line width=1pt,->,>=stealth] {P(m)}--{P(m+0.4*u)};")
for k,c0 in [(1,4.3+0.6j),(2,4.3-1.3j)]:
    vec=[np.prod([z[(j+i)%N] for i in range(k)]) for j in range(N)]; p=c0-0.5*sum(vec[:N//2])*0
    pts=[c0]
    for v in vec: pts.append(pts[-1]+0.55*v)
    b.append(f"\\draw[{G},line width=1pt] "+"--".join(P(q) for q in pts)+";")
    for q in pts[:-1]: b.append(f"\\fill[{G}] {P(q)} circle[radius=1.4pt];")
    b.append(f"\\node at {P(c0+1.15+0.45j)} {{$k={k}$}};")
out['gauge']=fig(b,"The matrix $BF_6$ as a gauge field on the ring: the arrow on the edge from $x_j$ to $x_{j+1}$ is the cyclic root $z_j=x_{j+1}/x_j$. At right, the products $z_jz_{j+1}\\ldots z_{j+k-1}$ along the $6$ arcs of length $k$, placed head to tail, close up into a polygon, which is the equation $\\sigma_k=0$, here for $k=1,2$.","gauge")
# 3. Backelin family at N=9, m=3
N=9; w=np.exp(2j*np.pi/N); c=np.array([1,np.exp(1.1j),np.exp(-2.3j)])
x=c[np.arange(N)%3]*w**(np.arange(N)**2); cols=[B,G,'white']
b=ring(0,1.9,N,fills=[cols[t%3] for t in range(N)],size=2.6)+hands(0,1.9,N,x,'black')
out['backelin']=fig(b,"A Backelin matrix at $N=9$, with $m=3$: the chirp $w^{t^2}$ modulated by $c_{t\\,(3)}$, the $3$ classes modulo $3$ being drawn in blue, gold and white, and the hands showing the entries. Rotating independently the hands in the gold and white classes keeps the matrix Hadamard.","backelin")
# 4. a zero of Haagerup's map at p=7
N=7; K=[1,3,5]; Aset=[2,3,6]
b=ring(0,1.9,N,fills=[B if (t==0 or t in K) else 'white' for t in range(N)],size=2.6)
b+=[f"\\draw[black!40] (0,0) circle[radius=1.05];"]
for t in range(1,N):
    q=ang(N,t,1.05); f='white' if t in Aset else G
    b.append(f"\\filldraw[draw=black!70,fill={f}] {P(q-0.07-0.07j)} rectangle {P(q+0.07+0.07j)};")
out['haagzero']=fig(b,"The zero of the map $\\psi$ associated to $A=\\{2,3,6\\}$ and $K=\\{1,3,5\\}$, at $p=7$. On the outer circle, the support $\\{0\\}\\cup K$ of $x$, in blue, and on the inner circle, the points $k\\neq0$ where $\\hat x_k=0$, which are those of $A$, empty, the others being in gold.","haagzero")
# 5. homotopy paths at p=5, coordinate x_1
p=5; w=np.exp(2j*np.pi/p); F=w**np.outer(np.arange(p),np.arange(p)); nz=list(range(1,p)); g=0.83
def zero(A,K):
    x=np.zeros(p,complex); x[0]=1
    if K: x[list(K)]=np.linalg.solve(F[np.ix_(A,K)],-np.ones(len(A)))
    Kc=[j for j in nz if j not in K]; Ac=[k for k in nz if k not in A]
    y=np.zeros(p,complex); y[0]=1; mAc=[(-k)%p for k in Ac]
    if Kc: y[Kc]=np.linalg.solve(F[np.ix_(mAc,Kc)],-np.ones(len(Kc)))
    return np.r_[x[1:],y[1:]]
def psi(z):
    x=np.r_[1,z[:p-1]]; y=np.r_[1,z[p-1:]]; xh=F@x; yh=F@y
    return np.r_[x[1:]*y[1:], xh[1:]*yh[(-np.arange(1,p))%p]]
def jac(z):
    x=np.r_[1,z[:p-1]]; y=np.r_[1,z[p-1:]]; xh=F@x; yh=F@y; m=p-1
    J=np.zeros((2*m,2*m),complex); J[:m,:m]=np.diag(y[1:]); J[:m,m:]=np.diag(x[1:])
    ks=np.arange(1,p); mk=(-ks)%p
    J[m:,:m]=yh[mk][:,None]*F[np.ix_(ks,nz)]; J[m:,m:]=xh[ks][:,None]*F[np.ix_(mk,nz)]
    return J
v=np.r_[np.ones(p-1),p*np.ones(p-1)]; tt=lambda s:s+1j*g*s*(1-s)
b=["\\draw[black!40] (0,0) circle[radius=1.3];","\\draw[black!20,->] (-2.6,0)--(2.6,0);","\\draw[black!20,->] (0,-2.6)--(0,2.6);"]
for s_ in range(p):
    for A in itertools.combinations(nz,s_):
        for K in itertools.combinations(nz,s_):
            zz=zero(list(A),list(K)); path=[zz[0]]; S=np.linspace(0,1,41)
            for s in S[1:]:
                for it in range(30):
                    zz=zz-np.linalg.solve(jac(zz),psi(zz)-tt(s)*v)
                path.append(zz[0])
            q=[1.3*u for u in path if abs(u)<2]
            if len(q)>1:
                b.append(f"\\draw[{B},line width=.4pt] "+"--".join(P(u) for u in q)+";")
            if abs(path[-1])<2: b.append(f"\\fill[{G}] {P(1.3*path[-1])} circle[radius=1.3pt];")
out['homotopy']=fig(b,"The $70$ paths of Theorem \\ref{thm:homotopy} at $p=5$, projected on the coordinate $x_1$, with the unit circle drawn, and the endpoints in gold. The $20$ endpoints on the circle are the circulant complex Hadamard matrices of order $5$, and the paths leaving the picture correspond to large values of $x_1$.","homotopy")
# 6. trapezoids at N=12
N=12; b=ring(0,1.9,N,size=2)
for (a,bb,c,d),col in [((1,2,4,3),B),((6,7,11,10),G)]:
    b.append(f"\\draw[{col},line width=1.2pt] {P(ang(N,a,1.9))}--{P(ang(N,c,1.9))} {P(ang(N,bb,1.9))}--{P(ang(N,d,1.9))};")
    b.append(f"\\draw[{col},dashed] {P(ang(N,a,1.9))}--{P(ang(N,bb,1.9))} {P(ang(N,c,1.9))}--{P(ang(N,d,1.9))};")
out['trapezoid']=fig(b,"Two interactions $x_a\\bar x_b\\bar x_cx_d$ of the energy $\\Phi$, at $N=12$, with $(a,b,c,d)=(1,2,4,3)$ and $(6,7,11,10)$. The condition $a-b=d-c$, that is, $a+c=b+d$, means that the chords $ac$ and $bd$ are parallel, so the interactions are the trapezoids inscribed in the $N$-gon.","trapezoid")
# 7. log-log plot of the partition function
data={3:([1,4,16,64],[3.286717e-02,7.769111e-03,1.921062e-03,4.790008e-04]),
      4:([0.25,1,4,16],[5.250502e-02,1.454330e-02,4.120174e-03,1.160432e-03]),
      5:([0.25,0.5,1,2],[2.385069e-03,5.629614e-04,1.380155e-04,3.422681e-05])}
sx,sy=2.0,0.9; X=lambda b_: np.log10(b_)*sx; Y=lambda z_: (np.log10(z_)+5)*sy
b=[f"\\draw[black!40,->] (-1.5,0)--(4.2,0) node[right]{{$\\log_{{10}}\\beta$}};",f"\\draw[black!40,->] (-1.5,0)--(-1.5,4.0) node[above]{{$\\log_{{10}}Z_N$}};"]
for e in [-1,0,1]: b.append(f"\\node[below] at ({X(10.0**e):.2f},0) {{${e}$}};")
for e in [-5,-4,-3,-2,-1]: b.append(f"\\node[left] at (-1.5,{Y(10.0**e):.2f}) {{${e}$}};")
for N_,col,mk in [(3,B,'circle'),(4,G,'circle'),(5,'black','circle')]:
    bs,zs=data[N_]; pts=[f"({X(u):.2f},{Y(z_):.2f})" for u,z_ in zip(bs,zs)]
    b.append(f"\\draw[{col},line width=1pt] "+"--".join(pts)+";")
    for q in pts: b.append(f"\\fill[{col}] {q} circle[radius=1.6pt];")
    b.append(f"\\node[{col},right] at {pts[-1]} {{$N={N_}$}};")
out['loglog']=fig(b,"The partition functions $Z_3,Z_4,Z_5$, computed by the trapezoid rule, in logarithmic scale. The slopes are $-1$ at $N=3$ and $-2$ at $N=5$, as predicted by Theorem \\ref{thm:laplace}, while at $N=4$ the slope is close to $-1$, instead of $-3/2$, because of the curves of Backelin matrices.","loglog",opts="font=\\small,x=1cm,y=1cm")
# 8. index 2 at p=13 and p=11
b=[]
for p_,c0 in [(13,0j),(11,5.0+0j)]:
    Q={(t*t)%p_ for t in range(1,p_)}
    if p_%4==1:
        r=1/(1+np.sqrt(p_)); a=r+1j*np.sqrt(1-r*r); bb=np.conj(a)
    else:
        a=(1-p_+2j*np.sqrt(p_))/(p_+1); bb=1
    x=np.array([1]+[a if t in Q else bb for t in range(1,p_)])
    b+=ring(c0,1.8,p_,fills=['white']+[B if t in Q else G for t in range(1,p_)],size=2.4,lr=1.24)+hands(c0,1.8,p_,x,'black',L=0.3)
out['index2']=fig(b,"The Bj\\\"orck matrices of simple index $2$ at $p=13$, with $Re(a)=1/(1+\\sqrt{13})$, and at $p=11$, where we obtain the Paley matrix with $a=z$, $b=1$. The squares modulo $p$ are in blue, the non-squares in gold, and the hands show the entries.","index2")
# 9. the squaring maps on roots of unity, which are the projections Z_16 -> Z_8 -> Z_4
b=[]
for n,r in [(16,2.0),(8,1.3),(4,0.65)]:
    b.append(f"\\draw[black!40] (0,0) circle[radius={r}];")
for n,r,r2,col in [(16,2.0,1.3,B),(8,1.3,0.65,G)]:
    for t in range(n):
        z1=ang(n,t,r); z2=ang(n//2,t%(n//2),r2)
        b.append(f"\\draw[{col},line width=.5pt] {P(z1)}--{P(z2)};")
for n,r in [(16,2.0),(8,1.3),(4,0.65)]:
    for t in range(n): b.append(f"\\filldraw[draw=black!70,fill=white] {P(ang(n,t,r))} circle[radius=2pt];")
out['folding']=fig(b,"The projections $\\mathbb Z_{16}\\to\\mathbb Z_8\\to\\mathbb Z_4$ used in the proof of Theorem \\ref{thm:turynodd}, drawn on the corresponding roots of unity, as the squaring maps $z\\to z^2$, in blue and gold. Each step identifies pairs of opposite points, and divides the coefficients of the sign vector by $2$, after summing.","folding")
# 10. difference sets
b=[]
for v_,D,c0 in [(7,[1,2,4],0j),(13,[0,1,3,9],4.4+0j),(11,sorted({(t*t)%11 for t in range(1,11)}),8.8+0j)]:
    b+=ring(c0,1.7,v_,fills=[B if t in D else 'white' for t in range(v_)],size=2.4,lr=1.22)
    for i,j in itertools.combinations(D,2):
        b.append(f"\\draw[{G},line width=.8pt] {P(ang(v_,i,1.7,c0))}--{P(ang(v_,j,1.7,c0))};")
out['diffsets']=fig(b,"The cyclic difference sets $\\{1,2,4\\}\\subset\\mathbb Z_7$, $\\{0,1,3,9\\}\\subset\\mathbb Z_{13}$, and the squares in $\\mathbb Z_{11}$, with parameters $(7,3,1)$, $(13,4,1)$, $(11,5,2)$. Each nonzero difference appears $\\lambda$ times among the chords, in gold, and dilating by a multiplier maps the picture to a rotated copy of itself.","diffsets")
# 11. Z_36 = Z_4 x Z_9
N=36; st=[B,G,'white','black!60']
b=ring(0,2.1,N,labels=False,fills=[st[t%4] for t in range(N)],size=2.4)
for t in range(0,N,4): b.append(f"\\node at {P(ang(N,t,2.45))} {{\\scriptsize ${t}$}};")
out['crt']=fig(b,"The decomposition $\\mathbb Z_{36}=\\mathbb Z_4\\times\\mathbb Z_9$, used with $u=3$: the classes of $t$ modulo $4$, in blue, gold, white and grey, support the components $H_0,H_1,H_2,H_3$ of the first row, each of them being a vector of signs on $\\mathbb Z_9$.","crt")
# 12. the sidelobe minimizer at N=12, and K_4
s=[1,1,1,1,1,-1,1,-1,1,1,-1,-1]; N=12
b=ring(0,1.9,N,fills=[B if q>0 else 'white' for q in s],size=2.6)
for t in range(6):
    col=B if s[t]*s[t+6]>0 else G
    b.append(f"\\draw[{col},line width=1pt] {P(ang(N,t,1.9))}--{P(ang(N,t+6,1.9))};")
b+=ring(5.0+0j,1.2,4,fills=['white',B,B,B],size=2.6,lab=['-','+','+','+'],lr=1.35)
out['sidelobe']=fig(b,"At left, a sign sequence of length $12$ with minimal sidelobe energy $E=16$, the signs $+$ being in blue: all its periodic autocorrelations vanish, except for $P(6)=4$, coming from the $6$ diameters, in blue when the signs agree, and in gold otherwise. At right, the matrix $K_4$, with $E=0$.","sidelobe")
# 13. flowers
b=[]
for N_,c0 in [(12,0j),(16,5.0+0j)]:
    w=np.exp(2j*np.pi/N_); Gm=w**(-np.outer(np.arange(N_),np.arange(N_)))/N_
    X_=np.load(f'ahm-{N_}.npy')
    def H(xx): return np.linalg.eigvalsh(np.array([[0.0]]))
    best=min(X_,key=lambda q: np.sum(np.abs(Gm@np.exp(1j*q))))
    u=Gm@np.exp(1j*best); r=1.7*np.sqrt(N_)*np.abs(u)
    b.append(f"\\draw[black!40,dashed] {P(c0)} circle[radius=1.7];")
    for t in range(N_):
        q=c0+r[t]*np.exp(2j*np.pi*t/N_)
        b.append(f"\\draw[{B},line width=1.2pt] {P(c0)}--{P(q)};")
        b.append(f"\\fill[{G}] {P(q)} circle[radius=1.8pt];")
out['flowers']=fig(b,"Flowers of $2$ circulant unitaries $U$ which are local maximizers of the $1$-norm on the circulant unitaries, but not global ones, at $N=12$ and $N=16$: the petal at $t$ has length $\\sqrt N|u_t|$, and the dashed circle is the level $1$, attained by the circulant complex Hadamard matrices.","flowers")

# 14. partial sums of the Gauss sums, at N=41 and N=43
b=[]
for N_,c0 in [(41,0j),(43,6.5+0j)]:
    t=np.arange(N_); S=np.r_[0,np.cumsum(np.exp(2j*np.pi*t*t/N_))]; sc=0.55
    b.append(f"\\draw[{B},line width=.6pt] "+"--".join(P(c0+sc*q) for q in S)+";")
    b.append(f"\\fill[{G}] {P(c0)} circle[radius=1.8pt];")
    b.append(f"\\fill[{G}] {P(c0+sc*S[-1])} circle[radius=1.8pt];")
    b.append(f"\\node[right] at {P(c0+sc*S[-1])} {{$G_{{{N_}}}$}};")
out['gausssum']=fig(b,"The partial sums $\\sum_{t\\leq T}w^{t^2}$, for $T=0,\\ldots,N-1$, at $N=41$ and $N=43$, going from $0$ to the Gauss sums $G_{41}=\\sqrt{41}$ and $G_{43}=i\\sqrt{43}$, and forming discrete versions of the spiral of the Fresnel integral.","gausssum")
# 15. the 2 families at N=4
b=[]
a=np.exp(0.7j)
for x,c0,lab in [(np.array([1,a,-1,a]),0j,"(1,a,-1,a)"),(np.array([1,a,1,-a]),5.0+0j,"(1,a,1,-a)")]:
    b+=ring(c0,1.4,4,fills=[B,G,B,G],size=2.6,lr=1.3)+hands(c0,1.4,4,x,'black',L=0.38)
    b.append(f"\\node at {P(c0-2.2j)} {{${lab}$}};")
out['order4']=fig(b,"The $2$ families of circulant complex Hadamard matrices of order $4$, drawn as clock diagrams, with the hands at $1$ and $3$, in gold, rotating together, with $a\\in\\mathbb T$.","order4")

# 16. Z_13^* via powers of 2, cosets of <3>
p=13; st=[B,G,'white','black!60']; N=12
elems=[pow(2,i,p) for i in range(N)]; H=[1,3,9]
cos={}
for e in elems:
    if e not in cos:
        c=len(set(cos.values())); 
        for h_ in H: cos[(e*h_)%p]=c
b=ring(0,1.9,N,lab=[str(e) for e in elems],fills=[st[cos[e]] for e in elems],size=2.8,lr=1.2)
out['primer']=fig(b,"The group $\\mathbb Z_{13}^*$, drawn on a circle via the powers $2^i$ of the generator $2$, with the $4$ cosets of the subgroup $\\langle3\\rangle=\\{1,3,9\\}$ in blue, gold, white and grey. They correspond to the $4$ prime ideals above $3$ in $\\mathbb Z[\\zeta_{13}]$, each having residue field of order $27$.","primer")
# 17. a Bjorck matrix of simple index 3 at p=13
p=13; g_=2; cls=np.zeros(p,int)
for i in range(p-1): cls[pow(g_,i,p)]=i%3
w=np.exp(2j*np.pi/p); reps=[pow(g_,i,p) for i in range(3)]
M=np.array([[np.sum(w**(k*np.arange(1,p))*(cls[1:]==c)) for c in range(3)] for k in reps])
rng=np.random.default_rng(5)
while True:
    th=2*np.pi*rng.random(3)
    for it in range(60):
        L=1+M@np.exp(1j*th); f=np.abs(L)**2-p
        J=2*np.real(np.conj(L)[:,None]*M*1j*np.exp(1j*th)[None,:])
        th=th-np.linalg.solve(J,f)
    if np.max(np.abs(np.abs(1+M@np.exp(1j*th))**2-p))<1e-10: break
z=np.exp(1j*th); x=np.array([1]+[z[cls[t]] for t in range(1,p)])
b=ring(0,1.9,p,fills=['black!60']+[[B,G,'white'][cls[t]] for t in range(1,p)],size=2.6,lr=1.22)+hands(0,1.9,p,x,'black',L=0.32)
out['index3']=fig(b,"A Bj\\\"orck matrix of simple index $3$ at $p=13$: the $3$ cosets of the cubic residues are in blue, gold and white, and the hands show the entries, which are constant on these cosets, with $x_0=1$.","index3")

# 18. the Barker sequence of length 13, and its aperiodic autocorrelations
a=[1,1,1,1,1,-1,-1,1,1,-1,1,-1,1]; n=13
b=ring(0,1.8,n,fills=[B if q>0 else 'white' for q in a],size=2.7,lr=1.22)
Ck=[int(np.dot(a[:n-k],a[k:])) for k in range(1,n)]
b.append("\\draw[black!40] (3.0,0)--(9.2,0);")
for k,c in enumerate(Ck,1):
    x0=3.0+0.5*k
    if c!=0: b.append(f"\\draw[{G},line width=3pt] ({x0:.2f},0)--({x0:.2f},{0.8*c:.2f});")
    else: b.append(f"\\fill[{G}] ({x0:.2f},0) circle[radius=1.6pt];")
    if k%2==0 or k==1: b.append(f"\\node[below] at ({x0:.2f},-0.05) {{\\scriptsize ${k}$}};")
b.append("\\node at (6.1,1.4) {$C_k$};")
out['barker']=fig(b,"The Barker sequence $+++++--++-+-+$ of length $13$, drawn on a circle, with the signs $+$ in blue, and its aperiodic autocorrelations $C_k$, for $k=1,\\ldots,12$, which are $0$ for $k$ odd, and $1$ for $k$ even.","barker")
# 19. the Boolean lattice of the subsets of I={3,5}, with the pairings
pos={'e':(0,0),'3':(2.4,0),'5':(0,2.4),'35':(2.4,2.4)}
lab={'e':'\\emptyset','3':'\\{3\\}','5':'\\{5\\}','35':'\\{3,5\\}'}
sg={'e':'+','3':'-','5':'-','35':'+'}
b=[]
for u_,v_,col in [('e','3',B),('5','35',B),('e','5',G),('3','35',G)]:
    (x1,y1),(x2,y2)=pos[u_],pos[v_]
    b.append(f"\\draw[{col},line width=1.2pt,->,>=stealth] ({x1+0.35*(x2-x1)/2.4:.2f},{y1+0.35*(y2-y1)/2.4:.2f})--({x2-0.35*(x2-x1)/2.4:.2f},{y2-0.35*(y2-y1)/2.4:.2f});")
for k_,(x,y) in pos.items():
    b.append(f"\\node[draw=black!60,circle,inner sep=1.5pt] at ({x},{y}) {{$x_{{{lab[k_]}}}^{{{sg[k_]}}}$}};")
out['pairing']=fig(b,"The alternating product $\\Delta(x)=x_\\emptyset x_{\\{3,5\\}}/x_{\\{3\\}}x_{\\{5\\}}$, for $u=15$, on the lattice of the subsets $S\\subset\\{3,5\\}$, with the exponents $\\varepsilon_S=\\pm1$. The pairings in the $3$-direction, in blue, and in the $5$-direction, in gold, write $\\Delta(x)$ as a product of ratios which are controlled at $3$, respectively at $5$.","pairing")
# 20. real circulant chains: c_N/(N sqrt N)
rows=[l.split() for l in open('ahmreal.txt').read().split('\n')[1:] if l.strip()]
Ns=[int(r[0]) for r in rows]; R=[float(r[2]) for r in rows]
X=lambda n_: 0.42*(n_-2); Y=lambda r_: 30*(r_-0.92)
b=[f"\\draw[black!40,->] (0,0)--({X(27):.2f},0) node[right]{{$N$}};",f"\\draw[black!40,->] (0,0)--(0,{Y(1.02):.2f});",f"\\draw[black!40,dashed] (0,{Y(1):.2f})--({X(26.5):.2f},{Y(1):.2f}) node[right]{{$1$}};"]
for n_ in [4,10,16,22]: b.append(f"\\node[below] at ({X(n_):.2f},0) {{${n_}$}};")
for r_ in [0.94,0.96,0.98]: b.append(f"\\node[left] at (0,{Y(r_):.2f}) {{${r_}$}};")
pts=[f"({X(n_):.2f},{Y(r_):.2f})" for n_,r_ in zip(Ns,R) if r_>0.92]
b.append(f"\\draw[{B},line width=.8pt] "+"--".join(pts)+";")
for q in pts: b.append(f"\\fill[{G}] {q} circle[radius=1.6pt];")
out['ahmreal']=fig(b,"The ratio $c_N/N\\sqrt N$ between the maximal energy of a real circulant chain and the bound $N\\sqrt N$, for $3\\leq N\\leq26$, computed by exhaustive search. The value $1$ is attained only at $N=4$, in agreement with Theorem \\ref{thm:realahm}.","ahmreal",opts="font=\\small,x=1cm,y=1cm")
# 21. the phase-polar iteration at N=12: deficits 1-Tr|S|/N sqrt N, in logarithmic scale
rows=[[float(x) for x in l.split()] for l in open('ahmiter.txt') if l.strip()]
X=lambda i: 0.026*i; Y=lambda d: -0.5*np.log10(d)
b=[f"\\draw[black!40,->] (0,0)--({X(410):.2f},0) node[right]{{iteration}};",f"\\draw[black!40,->] (0,0)--(0,{Y(1e-9):.2f});"]
for i in [0,100,200,300,400]: b.append(f"\\node[below] at ({X(i):.2f},0) {{${i}$}};")
for e in [2,4,6,8]: b.append(f"\\node[left] at (0,{Y(10**-e):.2f}) {{$10^{{-{e}}}$}};")
b.append(f"\\draw[{G},dashed] (0,{Y(1-0.996358):.2f})--({X(400):.2f},{Y(1-0.996358):.2f});")
for n_,E in enumerate(rows):
    pts=[]
    for i,d in enumerate(E):
        if d<1e-8: break
        if i%2==0: pts.append(f"({X(i):.2f},{Y(d):.2f})")
    b.append(f"\\draw[{B if n_<8 else G},line width={.6 if n_<8 else 1.1}pt] "+"--".join(pts)+";")
out['ahmiter']=fig(b,"The deficit $1-Tr|S|/N\\sqrt N$ along the iteration $s\\to s'$ from Theorem \\ref{thm:phasepolar}, at $N=12$, in logarithmic scale, for $10$ random starting points. The blue curves converge to circulant complex Hadamard matrices, some of them after a long stay at an intermediate level, and the gold ones converge to the circulant unitary with $||U||_1=41.4178$ from Figure \\ref{fig:flowers}, whose deficit is the dashed line.","ahmiter",opts="font=\\small,x=1cm,y=1cm")
# 22. the spurious local minima of E_p at N=12,14, followed from p=1 to p=4, in the units of Phi
P12=[[float(x) for x in l.split()] for l in open('pnorm-12.txt') if l.strip()]
P14=[[float(x) for x in l.split()] for l in open('pnorm-14.txt') if l.strip()]
X=lambda p_: 3.2*(p_-1); Y=lambda r_: 120*(r_-0.985)
b=[f"\\draw[black!40,->] (0,0)--({X(4.25):.2f},0) node[right]{{$p$}};",f"\\draw[black!40,->] (0,0)--(0,{Y(1.017):.2f});",f"\\draw[black!40,dashed] (0,{Y(1):.2f})--({X(4):.2f},{Y(1):.2f});"]
for p_,lab in [(1,"almost Hadamard"),(2,"entropy"),(4,"spin chain")]:
    b.append(f"\\draw[black!25,dotted] ({X(p_):.2f},0)--({X(p_):.2f},{Y(1.015):.2f}) node[{"above right" if p_==1 else "above"},font=\\scriptsize,black!70]{{{lab}}};")
    b.append(f"\\node[below] at ({X(p_):.2f},0) {{${p_}$}};")
b.append(f"\\node[below] at ({X(3):.2f},0) {{$3$}};")
for r_ in [0.99,1.0,1.01]: b.append(f"\\node[left] at (0,{Y(r_):.2f}) {{${r_:.2f}$}};")
for PP,col,lab in [(P12,G,"N=12"),(P14,B,"N=14")]:
    R2=[q[1] for q in PP if abs(q[0]-2)<1e-9][0]
    b.append(f"\\draw[{col},line width=1.1pt] "+"--".join(f"({X(q[0]):.2f},{Y(q[1]/R2):.2f})" for q in PP)+f" node[right,font=\\scriptsize]{{${lab}$}};")
out['pnorm']=fig(b,"The spurious local minima of the energies $E_p$ at $N=12$, in gold, and at $N=14$, in blue, followed from $p=1$ to $p=4$, with the value $R=E_p/c_p$ normalized by its value at $p=2$, which is $50.7670$ at $N=12$, and $1.6596$ at $N=14$. These are nondegenerate local minima for all $p\\in[1,4]$, corresponding at $p=1$ to the spurious maximizers of the $1$-norm, and at $p=4$ to spurious local minima of the energy $\\Phi$ of the spin chain.","pnorm",opts="font=\\small,x=1cm,y=1cm")
# 23. the bird: a chirp, as heard, and as seen by Fourier
N=16; t=np.linspace(0,N,1200)
b=[f"\\fill[{G}!60!black] (-1.25,-0.62) rectangle (0.95,-0.56);",
   f"\\draw[{G}!60!black,line width=1pt] (-0.2,-0.38)--(-0.25,-0.59) (0.1,-0.38)--(0.12,-0.59);",
   f"\\fill[{B}] (-0.55,0.02)--(-1.15,0.32)--(-1.05,0.08)--(-1.2,-0.05)--(-0.55,-0.12)--cycle;",
   f"\\fill[{B}] (0,0) ellipse[x radius=0.62,y radius=0.42];",
   f"\\fill[{B}] (0.55,0.38) circle[radius=0.27];",
   f"\\fill[{B}!70!white] (-0.38,0.08) .. controls (-0.05,0.32) and (0.28,0.15) .. (0.3,-0.06) .. controls (0.05,-0.12) and (-0.2,-0.08) .. cycle;",
   f"\\fill[white] (0.62,0.45) circle[radius=0.07];", f"\\fill[black] (0.64,0.45) circle[radius=0.035];",
   f"\\fill[{G}] (0.78,0.44)--(1.08,0.52)--(0.8,0.36)--cycle;", f"\\fill[{G}] (0.8,0.32)--(1.05,0.22)--(0.77,0.26)--cycle;"]
X=lambda u: 1.35+0.42*u; Y=lambda v: 0.37+0.42*v
b.append(f"\\draw[{B},line width=0.8pt] "+" ".join(("--" if i else "")+f"({X(u):.3f},{Y(np.cos(np.pi*u*u/N)):.3f})" for i,u in enumerate(t))+";")
for u in range(N): b.append(f"\\fill[{G}] ({X(u):.2f},{Y(np.cos(np.pi*u*u/N)):.2f}) circle[radius=1.3pt];")
b.append(f"\\node[below] at ({X(N/2):.2f},-0.25) {{$Re(e^{{\\pi it^2/{N}}})$}};")
x0=9.0
for k in range(N): b.append(f"\\fill[{G}] ({x0+0.16*k:.2f},-0.5) rectangle ({x0+0.16*k+0.11:.2f},0.9);")
b.append(f"\\draw[black!40] ({x0-0.1:.2f},-0.5)--({x0+0.16*N:.2f},-0.5);")
b.append(f"\\node[below] at ({x0+0.08*N:.2f},-0.5) {{$|\\widehat h_k|=4$}};")
out['bird']=fig(b,"The chirp $h_t=e^{\\pi it^2/N}$ at $N=16$, as sung by a bird, with the real parts of $h_t$ in gold, on a wave whose frequency grows linearly, and as seen by Fourier, the moduli of the Fourier coefficients $\\widehat h_k$ being all equal to $\\sqrt{16}=4$.","bird",opts="font=\\small,x=1cm,y=1cm")
# 24. Williamson matrices at n=7, drawn on 4 rings
W=[[int(x) for x in l.split()] for l in open('williamson.txt') if l.strip()]
b=[]
for i,(r,name) in enumerate(zip(W,"ABCD")):
    c=complex(3.0*i,0)
    b+=ring(c,0.95,7,labels=False,fills=[B if v==1 else G for v in r],size=2.6)
    b.append(f"\\draw[black!30,dashed] {P(c-1.25)}--{P(c+1.25)};")
    b.append(f"\\node at {P(c-1.55j)} {{${name}$, sum ${sum(r)}$}};")
out['williamson']=fig(b,"Williamson matrices of order $n=7$: the first rows of the symmetric circulant matrices $A,B,C,D$, drawn on circles, with the entries $1$ in blue and $-1$ in gold, each row being symmetric with respect to the dashed axis, and with row sums satisfying $3^2+3^2+3^2+1^2=28$.","williamson",opts="font=\\small,x=1cm,y=1cm")
# 25. a Menon difference set in Z_6 x Z_6
M=np.loadtxt('menon.txt',dtype=int); b=[]
for i in range(6):
    for j in range(6):
        b.append(f"\\filldraw[draw=black!50,fill={B if M[i,j]==1 else 'white'}] ({0.55*j:.2f},{-0.55*i:.2f}) rectangle ({0.55*j+0.55:.2f},{-0.55*i+0.55:.2f});")
for i in range(6):
    b.append(f"\\node at ({-0.3:.2f},{-0.55*i+0.275:.2f}) {{\\scriptsize ${i}$}};"); b.append(f"\\node at ({0.55*i+0.275:.2f},{0.8:.2f}) {{\\scriptsize ${i}$}};")
out['menon']=fig(b,"A Menon difference set $D\\subset\\mathbb Z_6\\times\\mathbb Z_6$, with parameters $(36,15,6)$, found by the program {\\tt menon.py}: the $15$ elements of $D$ are in blue, and the function equal to $1$ on $D$ and to $-1$ outside produces a group-developed Hadamard matrix of order $36$, while no such matrix exists over $\\mathbb Z_{36}$.","menon",opts="font=\\small,x=1cm,y=1cm")
# 26. the chirp polynomial on the whole circle, N=32
V=[float(x) for x in open('flat.txt')]; M_=len(V)-1; Nn=32
X=lambda u: 10*u/M_; Y=lambda v: 2.2*v
b=[f"\\draw[black!40,->] (0,0)--(10.4,0) node[right]{{$\\theta$}};",f"\\draw[black!40,->] (0,0)--(0,{Y(1.5):.2f});",f"\\draw[black!40,dashed] (0,{Y(1):.2f})--(10,{Y(1):.2f});"]
for v_ in [0.5,1.0,1.5]: b.append(f"\\node[left] at (0,{Y(v_):.2f}) {{${v_}$}};")
b.append(f"\\node[below] at (0,0) {{$0$}};"); b.append(f"\\node[below] at (10,0) {{$2\\pi$}};")
b.append(f"\\draw[{B},line width=0.7pt] "+"--".join(f"({X(i):.3f},{Y(V[i]):.3f})" for i in range(0,M_+1,2))+";")
for k in range(Nn+1): b.append(f"\\fill[{G}] ({10*k/Nn:.3f},{Y(1):.3f}) circle[radius=1.5pt];")
out['flat']=fig(b,"The modulus $|P(e^{-i\\theta})|/\\sqrt N$ of the polynomial $P(z)=\\sum_th_tz^t$ of the chirp $h_t=e^{\\pi it^2/N}$, at $N=32$. It equals $1$ at the $N$-th roots of unity, in gold, stays below $1.36$ on the whole circle, and vanishes at a single point, between $2$ consecutive roots of unity.","flat",opts="font=\\small,x=1cm,y=1cm")
# 27. real circulant almost Hadamard matrices: Paley at N=11, planar at N=13, and L_9
def dsahm(N,D):
    k=len(D); lam=k*(k-1)//(N-1); n=k-lam
    x=(1-(N-k)/np.sqrt(n))/N; y=(1+k/np.sqrt(n))/N; u=np.full(N,y); u[list(D)]=x; return u
t9=np.arange(9)
rows=[(dsahm(11,sorted({(a*a)%11 for a in range(1,11)})),0j,"$N=11$, Paley"),(dsahm(13,[0,1,3,9]),4.6+0j,"$N=13$, planar"),((-1.0)**t9/(9*np.cos(np.pi*t9/9)),9.2+0j,"$N=9$, $L_9$")]
b=[]
for u,c0,lab in rows:
    N_=len(u); r=1.5*np.sqrt(N_)*np.abs(u)
    b.append(f"\\draw[black!40,dashed] {P(c0)} circle[radius=1.5];")
    for t in range(N_):
        q=c0+min(r[t],2.3)*np.exp(2j*np.pi*t/N_); col=B if u[t]>0 else G
        b.append(f"\\draw[{col},line width=1.2pt] {P(c0)}--{P(q)};")
        b.append(f"\\fill[{col}] {P(q)} circle[radius=1.8pt];")
    b.append(f"\\node at {P(c0-2.6j)} {{{lab}}};")
out['ahmdiff']=fig(b,"Flowers of real circulant almost Hadamard matrices $\\sqrt NU$: the petal at $t$ has length $\\sqrt N|u_t|$, in blue when $u_t>0$ and in gold when $u_t<0$, and the dashed circle is the level $1$ of the Hadamard matrices. At left and in the middle, the matrices from Theorem \\ref{thm:diffahm}, for the squares in $\\mathbb Z_{11}$ and for $\\{0,1,3,9\\}\\subset\\mathbb Z_{13}$, which are nearly flat. At right, the matrix $L_9$, whose $2$ longest petals, of length $1.92$, are cut.","ahmdiff",opts="font=\\small,x=1cm,y=1cm")
for k,vv in out.items(): open(f'fig-{k}.tex','w').write(vv)
print(" ".join(f"{k}:{len(vv)//1000}KB" for k,vv in out.items()))
