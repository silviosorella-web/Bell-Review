# Numerics for "The Bell-CHSH Inequality and Modular Theory"

Programs that recompute the numerical tables of the review from the formulas
in the text and compare each value with the printed one.

Requirements: Python 3 and NumPy (`pip install numpy`).

Run everything:

    python3 run_all.py

It takes a few seconds, prints the comparison and writes CSV files to `output/`.

| File | What it computes |
|---|---|
| `common.py` | Half-Gaussian and smooth bump seeds, spectral moments, Simpson quadrature |
| `odd_majorana.py` | Odd Majorana fields: worked test and two-profile table |
| `even_bilinears.py` | Even bilinears: matrix T at sigma = 0.10, two-profile table, translated band at a = d = 0.04 |
| `scalar_weyl.py` | Scalar Weyl polynomials: the three Fejer tables, fixed-degree limits, six-term example |
| `run_all.py` | Runs the three calculations |

The scalar values quoted for 1+d dimensions are those of the high-degree table,
since the Bell sum depends only on the two moments.

Not recomputed: the flat-band value S = 2.80027 at degree 511, quoted from the
finite Weyl polynomials paper, because its band parameters are not given in the
review. Its fixed-degree limit, 2.80177, is recomputed.
