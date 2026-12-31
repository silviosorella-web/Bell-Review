"""Scalar field: finite Weyl polynomials with Fejer coefficients.

Reproduces Tables "half-gaussian-weyl", "profile-scalar" and "high-fejer",
the fixed-degree limits and the six-term polynomial example. The Bell sum
depends only on mu_+ and mu_-, so the lifted seeds in 1+d dimensions give
the same numbers.
"""
import math

import numpy as np

from common import DEFICITS, SQRT2, Checker, write_csv


def fejer(N):
    """Odd harmonics n and coefficients c_n of F_N / ||F_N||, N odd."""
    n = np.arange(1, N + 1, 2)
    c = (1 - n / (N + 1.0)) * np.where(n % 4 == 1, 1.0, -1.0) / n
    return n, c / c.sum()          # the supremum is attained at x = 0


def limit(N):
    return SQRT2 * float(np.sum(fejer(N)[1] ** 2))


def bell(n, c, u, v, block=512):
    """S = 2 sqrt2 |E|, exponent written as 2(na +- rb)^2 + r^2 - n^2."""
    a, b = u ** -0.5, v ** -0.5
    n = n.astype(float)
    total = 0.0
    for i in range(0, n.size, block):
        nn, cc = n[i:i + block, None], c[i:i + block]
        for eps in (1.0, -1.0):
            q = 2 * (nn * a + eps * n * b) ** 2 + n * n - nn * nn
            total += float(cc @ np.exp(-math.pi / 4 * q) @ c)
    return SQRT2 * abs(total)


def s_scalar(sigma, N, seed):
    n, c = fejer(N)
    return bell(n, c, *DEFICITS[seed](sigma))


T_WEYL_DEG = (1, 9, 63, 511)
T_WEYL = {1e-2: (1.366463, 2.165941, 2.405472, 2.446054),
          1e-3: (1.409364, 2.280178, 2.628834, 2.699026),
          1e-4: (1.413728, 2.293287, 2.679083, 2.775624),
          1e-5: (1.414165, 2.294620, 2.686267, 2.796721),
          1e-6: (1.414209, 2.294753, 2.687032, 2.801122)}
T_WEYL_LIMIT = (1.414214, 2.294768, 2.687118, 2.801768)
T_PROFILE = {2e-2: (2.061791, 2.156037, 2.258846, 2.390465, 2.291282, 2.430024),
             2e-3: (2.266057, 2.278918, 2.589937, 2.624969, 2.651118, 2.694074),
             2e-4: (2.291810, 2.293157, 2.671895, 2.678421, 2.761482, 2.774180),
             2e-5: (2.294471, 2.294607, 2.685428, 2.686193, 2.793138, 2.796369)}
T_HIGH = {511: (2.793138, 2.796369, 2.800524, 2.801068, 2.801768),
          1535: (2.805345, 2.809332, 2.815262, 2.816264, 2.817915),
          2047: (2.806896, 2.810988, 2.817192, 2.818283, 2.820223),
          3071: (2.808454, 2.812653, 2.819142, 2.820328, 2.822656),
          4095: (2.809235, 2.813488, 2.820125, 2.821361, 2.823938),
          6143: (2.810018, 2.814326, 2.821112, 2.822400, 2.825283),
          8191: (2.810409, 2.814745, 2.821608, 2.822922, 2.825989)}


def main():
    chk = Checker()

    rows = []
    for s, printed in T_WEYL.items():
        vals = [s_scalar(s, N, "gaussian") for N in T_WEYL_DEG]
        for N, x, p in zip(T_WEYL_DEG, vals, printed):
            chk(f"half-Gaussian, sigma={s}, degree {N}", x, p)
        rows.append([s] + vals)
    lims = [limit(N) for N in T_WEYL_DEG]
    for N, x, p in zip(T_WEYL_DEG, lims, T_WEYL_LIMIT):
        chk(f"limit, degree {N}", x, p)
    rows.append(["limit"] + lims)
    write_csv("table_half_gaussian_weyl.csv",
              ["sigma"] + [f"degree_{N}" for N in T_WEYL_DEG], rows)

    rows = []
    for s, printed in T_PROFILE.items():
        vals = [s_scalar(s, N, seed) for N in (9, 63, 511)
                for seed in ("gaussian", "bump")]
        for k, (x, p) in enumerate(zip(vals, printed)):
            chk(f"profile-scalar, sigma={s}, column {k+1}", x, p)
        rows.append([s] + vals)
    write_csv("table_profile_scalar.csv",
              ["sigma"] + [f"degree_{N}_{q}" for N in (9, 63, 511)
                           for q in ("gaussian", "bump")], rows)

    rows = []
    for N, printed in T_HIGH.items():
        vals = [s_scalar(s, N, seed) for s in (2e-5, 2e-6)
                for seed in ("gaussian", "bump")] + [limit(N)]
        for k, (x, p) in enumerate(zip(vals, printed)):
            chk(f"high-fejer, degree {N}, column {k+1}", x, p)
        rows.append([N] + vals)
    write_csv("table_high_fejer.csv",
              ["degree", "gaussian_2e-5", "bump_2e-5", "gaussian_2e-6",
               "bump_2e-6", "limit"], rows)

    # six Weyl terms per axis: unit supremum and spectral limit
    c6 = np.array([6 / 5, -3 / 10, 1 / 10])
    x = np.linspace(0, 2 * math.pi, 200001)
    sup = np.abs(sum(c * np.cos(k * x) for c, k in zip(c6, (1, 3, 5)))).max()
    chk("six-term polynomial, supremum", float(sup), 1.0, 9)
    chk("six-term polynomial, limit", SQRT2 * float(c6 @ c6), 77 * SQRT2 / 50, 9)

    ok = chk.report("Scalar Weyl polynomials")

    # stability under doubling of the Simpson grid
    n, c = fejer(511)
    diff = max(abs(bell(n, c, *DEFICITS["bump"](s, 1200))
                   - bell(n, c, *DEFICITS["bump"](s, 2400))) for s in T_PROFILE)
    print(f"   bump, Simpson 1200 vs 2400 intervals: largest change {diff:.1e}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
