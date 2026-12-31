"""Seeds, spectral moments and helpers shared by all the scripts.

Notation follows the review: delta = exp(-2 pi K); mu_+ and mu_- are the
integrals of exp(-+2 pi omega)|h(omega)|^2 over omega > 0.
"""
import csv
import math
import os

import numpy as np

SQRT2 = math.sqrt(2.0)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


# ---------- smooth compact bump on [0,1], composite Simpson rule ----------
def bump_grid(n=2400):
    """Nodes t and weights w including b(t)^2, normalized to sum(w) = 1."""
    if n % 2:
        raise ValueError("Simpson's rule needs an even number of intervals")
    t = np.linspace(0.0, 1.0, n + 1)
    simpson = np.ones(n + 1)
    simpson[1:-1:2] = 4.0
    simpson[2:-1:2] = 2.0
    b2 = np.zeros(n + 1)
    x = t[1:-1]
    b2[1:-1] = np.exp(2.0 * (4.0 - 1.0 / (x * (1.0 - x))))
    w = simpson * b2
    return t, w / w.sum()


def bump_nu2(n=2400):
    t, w = bump_grid(n)
    return float(w @ t**2)


def matched_a(sigma, n=2400):
    """Support length with the same rms boost frequency as the Gaussian."""
    return sigma / math.sqrt(2.0 * bump_nu2(n))


# ---------- u = 1 - mu_+ and v = mu_- - 1, without cancellation ----------
def deficits_gaussian(sigma):
    x = math.pi * sigma
    e = math.expm1(x * x)
    return (math.erf(x) - e * math.erfc(x),
            math.erf(x) + e * (1.0 + math.erf(x)))


def deficits_bump(sigma, n=2400):
    t, w = bump_grid(n)
    a = matched_a(sigma, n)
    return (float(-(w @ np.expm1(-2 * math.pi * a * t))),
            float(w @ np.expm1(2 * math.pi * a * t)))


DEFICITS = {"gaussian": deficits_gaussian, "bump": deficits_bump}


# ---------- comparison with the printed values and CSV output ----------
class Checker:
    def __init__(self):
        self.n = 0
        self.bad = []

    def __call__(self, label, value, printed, decimals=6):
        self.n += 1
        ok = abs(value - printed) <= 0.5001 * 10.0 ** (-decimals)
        if not ok:
            self.bad.append((label, value, printed))
        return ok

    def report(self, title):
        print(f"{title}: {self.n - len(self.bad)} of {self.n} printed values reproduced")
        for label, value, printed in self.bad:
            print(f"   DIFFERENT  {label}: computed {value:.9f}, printed {printed}")
        return not self.bad


def write_csv(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(header)
        for row in rows:
            wr.writerow([f"{x:.9f}" if isinstance(x, float) and abs(x) > 1e-2
                         else x for x in row])
