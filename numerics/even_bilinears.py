"""Even Majorana bilinears.

1. Centered auxiliary mode (y - M_X) h: matrix T at sigma = 0.10 and Table
   "profile-bilinear", for both seeds.
2. Translated auxiliary band: closed formula at a = d = 0.04.

As independent checks, the Gram matrices are also built directly from the
wave functions, and the effective two-qubit density matrix is tested for
positivity.
"""
import math

import numpy as np

from common import SQRT2, Checker, bump_grid, matched_a, write_csv


# ---------- moments of y = omega/sigma ----------
def moments_gaussian(sigma):
    """m_k and J_{X,k}, k=0,1,2, from the closed formulas."""
    def J(c):
        j0 = math.exp(c * c / 4) * math.erfc(-c / 2)
        return np.array([j0,
                         1 / math.sqrt(math.pi) + c / 2 * j0,
                         (0.5 + c * c / 4) * j0 + c / (2 * math.sqrt(math.pi))])
    c = 2 * math.pi * sigma
    return J(0.0), {"R": J(-c), "L": J(c)}


def moments_bump(sigma, n=2400):
    t, w = bump_grid(n)
    a = matched_a(sigma, n)
    y, om = a * t / sigma, a * t
    mom = lambda f: np.array([float(w @ (f * y**k)) for k in range(3)])
    return mom(np.ones_like(y)), {"R": mom(np.exp(-2 * math.pi * om)),
                                  "L": mom(np.exp(2 * math.pi * om))}


MOMENTS = {"gaussian": moments_gaussian, "bump": moments_bump}


# ---------- same-side entries and cross block ----------
def blocks(sigma, seed):
    m, J = MOMENTS[seed](sigma)
    M, D, I0, bloch = {}, {}, {}, {}
    for X in "RL":
        I = m + J[X]
        I0[X], M[X] = I[0], I[1] / I[0]
        D[X] = I[2] - I[1] ** 2 / I[0]
        bloch[X] = np.array([-2 * (m[1] - M[X]) / math.sqrt(I0[X] * D[X]),
                             0.0, (1 - J[X][0]) / I0[X]])
    e = m[2] - m[1] * (M["R"] + M["L"]) + M["R"] * M["L"]
    p = 1 / math.sqrt(I0["R"] * I0["L"])
    C = 2 * np.array([
        [p, 0, (m[1] - M["L"]) / math.sqrt(I0["R"] * D["L"])],
        [0, p, 0],
        [(m[1] - M["R"]) / math.sqrt(D["R"] * I0["L"]), 0,
         e / math.sqrt(D["R"] * D["L"])]])
    return bloch["R"], bloch["L"], C


def pauli_matrix(a, b, C):
    """T_ij = a_i b_j - C_km C_ln + C_kn C_lm, cyclic (i,k,l) and (j,m,n)."""
    T = np.empty((3, 3))
    for i in range(3):
        k, l = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            m, n = (j + 1) % 3, (j + 2) % 3
            T[i, j] = a[i] * b[j] - C[k, m] * C[l, n] + C[k, n] * C[l, m]
    return T


def s_plane(T):
    return SQRT2 * abs(T[0, 0] + T[1, 1])


def s_opt(T):
    t = np.linalg.svd(T, compute_uv=False)
    return 2 * math.hypot(t[0], t[1])


# ---------- independent checks ----------
def blocks_direct(sigma, n=200001):
    """Half-Gaussian blocks by quadrature of the localized wave functions.

    Each vector is stored by its components on omega>0 and at -omega.
    """
    y = np.linspace(0.0, 14.0, n)
    w = np.ones(n)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    w *= (y[1] - y[0]) / 3
    h = np.sqrt(2 / math.sqrt(math.pi)) * np.exp(-y * y / 2)
    r = np.exp(-math.pi * sigma * y)

    def ip(f, g):
        return np.sum(w * (np.conj(f[0]) * g[0] + np.conj(f[1]) * g[1]))

    axes = {}
    for X, wt, ph in (("R", r, 1.0), ("L", 1 / r, 1j)):
        dens = w * (1 + wt**2) * h * h
        b = np.sum(dens * y) / np.sum(dens)
        axes[X] = []
        for u in (h + 0j, 1j * h, (y - b) * h + 0j):
            f = (ph * u, ph * wt * np.conj(u))
            nrm = math.sqrt(ip(f, f).real)
            axes[X].append((f[0] / nrm, f[1] / nrm))
    gram = lambda A, B: np.array([[ip(f, g) for g in B] for f in A])
    GR, GL = gram(axes["R"], axes["R"]), gram(axes["L"], axes["L"])
    GC = gram(axes["R"], axes["L"])
    # real orthonormality on each side, purely imaginary cross block
    err = max(np.abs(GR.real - np.eye(3)).max(),
              np.abs(GL.real - np.eye(3)).max(), np.abs(GC.real).max())
    pick = lambda G: np.array([G[1, 2], G[2, 0], G[0, 1]]).imag
    return pick(GR), pick(GL), GC.imag, err


def min_eigenvalue(a, b, T):
    s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]),
         np.array([[1, 0], [0, -1]], complex)]
    one = np.eye(2)
    rho = np.kron(one, one).astype(complex)
    for i in range(3):
        rho += a[i] * np.kron(s[i], one) + b[i] * np.kron(one, s[i])
        for j in range(3):
            rho += T[i, j] * np.kron(s[i], s[j])
    return float(np.linalg.eigvalsh(rho / 4).min())


# ---------- translated auxiliary band ----------
def translated_band(a, d, n=2400):
    t, w = bump_grid(n)
    I = float(w @ np.cosh(2 * math.pi * a * (t - 0.5)))
    G = 2 / math.sqrt(1 + 2 * I * math.cosh(math.pi * a) + I * I)
    F = 2 / math.sqrt(1 + 2 * I * math.cosh(math.pi * (2 * d + a)) + I * I)
    mp, mm = math.exp(-math.pi * a) * I, math.exp(math.pi * a) * I
    z = ((1 - mp) * (1 - mm) - 4) / ((1 + mp) * (1 + mm))
    return 2 * SQRT2 * G * F, s_opt(np.diag([-G * F, -G * F, z]))


T_PRINTED = [[-0.891834, 0, 0.119700], [0, -0.891834, 0], [-0.134513, 0, -0.965083]]
TABLE = {0.02: (2.815390, 2.820899, 2.822455, 2.825318),
         0.05: (2.748082, 2.782089, 2.791378, 2.809180),
         0.10: (2.522489, 2.652679, 2.684054, 2.754001),
         0.20: (1.810254, 2.248897, 2.305742, 2.567151)}


def main():
    chk = Checker()
    T = pauli_matrix(*blocks(0.10, "gaussian"))
    for i in range(3):
        for j in range(3):
            chk(f"T_{i+1}{j+1} at sigma=0.10", T[i, j], T_PRINTED[i][j])
    write_csv("gaussian_T_sigma_0.10.csv", ["T_i1", "T_i2", "T_i3"],
              [[float(x) for x in row] for row in T])

    rows, worst, lowest = [], 0.0, 1.0
    for s, printed in TABLE.items():
        vals = []
        for seed in ("gaussian", "bump"):
            a, b, C = blocks(s, seed)
            T = pauli_matrix(a, b, C)
            lowest = min(lowest, min_eigenvalue(a, b, T))
            vals += [s_plane(T), s_opt(T)]
        for name, v, p in zip(("Gaussian plane", "Gaussian opt",
                               "bump plane", "bump opt"), vals, printed):
            chk(f"{name}, sigma={s}", v, p)
        rows.append([s] + vals)
        a, b, C = blocks(s, "gaussian")
        a2, b2, C2, err = blocks_direct(s)
        worst = max(worst, err, np.abs(a - a2).max(), np.abs(b - b2).max(),
                    np.abs(C - C2).max())
    write_csv("table_profile_bilinear.csv",
              ["sigma", "gaussian_plane", "gaussian_opt", "bump_plane", "bump_opt"], rows)

    plane, opt = translated_band(0.04, 0.04)
    chk("translated band, plane", plane, 2.77241, 5)
    chk("translated band, optimized", opt, 2.80004, 5)
    write_csv("translated_band_a_d_0.04.csv", ["plane", "optimized"], [[plane, opt]])

    ok = chk.report("Even Majorana bilinears")
    print(f"   direct Gram matrices vs closed formulas: largest difference {worst:.1e}")
    print(f"   smallest eigenvalue of the two-qubit density matrices: {lowest:.3e}")
    return ok and worst < 1e-8 and lowest > -1e-12


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
