# Circulant Hadamard matrices, old and new

**Teo 2.0 and Opus 5.5**, December 2026

A survey of the circulant Hadamard matrices, real, Butson and complex, with full proofs. The eigenvalues of such a matrix are given by a Fourier transform, and have constant modulus, and this brings in Fourier analysis, via the theorems of Gauss, Björck, Backelin and Haagerup, and arithmetic, via the self-conjugacy and field descent methods of Turyn and Schmidt, up to the recently announced proof of the circulant Hadamard conjecture by OpenAI. Some new results are added along the way.

## Summary

- **Fourier analysis.** The criterion of Björck, the chirps and their origins in radar, the Gauss sums, and the biunimodular vectors.
- **Cyclic roots.** The Backelin families, the classification at orders 4 and 6, and the counting theorem of Haagerup at prime orders, made constructive by a homotopy starting from explicit zeros. All the cyclic 11-roots are recomputed numerically: 184756 roots, all simple, of which 18744 are unimodular.
- **Spin chain.** The circulant complex Hadamard matrices as ground states of a spin chain, whose partition function has low temperature asymptotics given by a weighted count C_N, when the ground states are finite in number and nondegenerate. The contributions of the chirps are computed explicitly, and involve the fundamental unit and the class number of Q(√p).
- **Arithmetic.** The Butson circulants and Weil numbers, the Björck matrices of simple index 2 and 3, the self-conjugacy and field descent methods, the difference sets, and the classification of the circulant complex Hadamard matrices having 2 distinct entries.
- **Spin models.** A Fourier criterion for wildness, and non-wild circulant examples, coming from tensor products.
- **The real case.** The proof of the circulant Hadamard conjecture from OpenAI, in a self-contained form, with its consequences for the sidelobes and the Barker sequences, and the constructions of Williamson and Menon.
- **Almost Hadamard circulants.** Real circulant almost Hadamard matrices from difference sets, and their twists, and the PeCAN algorithm from signal processing, and its versions for the p-norms with 1 ≤ p < 2, as ascent algorithms whose fixed points are critical points on the unitary group.
- **Energies.** The 1-norm, the entropy and the energy of the spin chain as members of a family of p-energies, with the same behavior around the ground states, their spurious local minima, and the flat polynomials.

## Contents

- `040.pdf`, `040.tex`: the paper.
- 27 Python programs, with their data and output files, as follows.

## Programs

| File | Content | Section |
|------|---------|---------|
| `draw.py` | TikZ code of the figures | all |
| `smallorders.py` | Circulant complex Hadamard matrices of orders 4 and 6 | 2 |
| `backelin.py` | Check of the Backelin families of cyclic N-roots | 2 |
| `unimodular.py` | Unimodular cyclic N-roots, by Newton's method from random starts | 2 |
| `haagerup.py` | Haagerup homotopy, all the cyclic p-roots from the explicit zeros | 3 |
| `retrack.py` | Re-tracking of the coinciding or failed paths of `haagerup.py` | 3 |
| `merge.py` | Counts of the distinct and unimodular cyclic p-roots | 3 |
| `partition.py` | Jacobians at the ground states, weighted counts C_N, partition functions | 4 |
| `chirpweight.py` | Contributions of the chirps to C_p, and the class number identity | 4 |
| `butson.py` | Counts of the circulant Butson matrices, by exhaustive search | 5 |
| `index2.py` | Björck matrices of simple index 2 | 5 |
| `index3.py` | Björck matrices of simple index 3 | 5 |
| `twovalued.py` | 2-valued circulant complex Hadamard matrices from difference sets | 7 |
| `menon.py` | Menon difference sets in the abelian groups of order 36 | 7 |
| `planar.py` | Dimensions of the planar algebras, at small k | 8 |
| `sidelobes.py` | Minimal periodic sidelobe energies of sign sequences | 10 |
| `barker.py` | Barker sequences, by exhaustive search | 10 |
| `williamson.py` | Williamson matrices of odd order | 10 |
| `ahmdiff.py` | Real circulant almost Hadamard matrices from difference sets | 11 |
| `ahmtwist.py` | Twisted versions, and the local maximality criterion on O_N | 11 |
| `ahmreal.py` | Maximal energies of the real circulant chains | 11 |
| `ahmcirc.py` | Local maximizers of the 1-norm on the circulant unitaries | 11 |
| `ahmcheck.py` | Newton refinement and Hessian of these maximizers | 11 |
| `ahmfull.py` | Hessian of the 1-norm on the whole unitary group at these points | 11 |
| `ahmiter.py` | The phase-polar iteration, or PeCAN algorithm | 11 |
| `pnorm.py` | p-energies, spurious local minima, continuation in p, p-norm iteration | 11, 12 |
| `flat.py` | Flatness of the chirps on the circle, merit factors of Legendre sequences | 12 |

| Data file | Content |
|-----------|---------|
| `unimodular-N.npy` | Unimodular cyclic N-roots, for N = 2, 3, 5, 6, 7, 10, 11 |
| `ahm-N.npy` | Non-global critical points of the 1-norm on the circulant unitaries, for 6 ≤ N ≤ 16 |
| `pnorm-12.txt`, `pnorm-14.txt` | Continuation in p of the spurious minima at N = 12, 14 |
| `pnorm-table.txt`, `pnorm-branches.txt` | Spurious minima of the p-energies, and their continuation in p |
| `ahmiter.txt`, `ahmreal.txt`, `ahmtwist.txt`, `chirpweight.txt`, `flat.txt`, `menon.txt`, `williamson.txt` | Outputs of the corresponding programs |

## Running the code

The programs need Python 3, NumPy and SciPy, and are run from the folder containing them, for instance:

```
python3 unimodular.py 7 40000
python3 haagerup.py 7
python3 partition.py
python3 chirpweight.py
python3 pnorm.py table 200
python3 pnorm.py branches
python3 ahmtwist.py
python3 draw.py
```

At p = 11, the homotopy has 184756 paths, and is best run in shards, as `python3 haagerup.py 11 s 8` for s = 0, ..., 7, followed by `python3 retrack.py 11 8` and `python3 merge.py 11`. This is by far the longest computation, followed by `pnorm.py table`, while the other programs take from a few seconds to a few minutes.


