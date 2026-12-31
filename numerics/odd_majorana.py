"""Odd Majorana fields: S_odd = 4 sqrt2 / sqrt((1+mu_+)(1+mu_-)).

Reproduces the table of the worked half-Gaussian test and Table "profile-odd".
"""
import math

from common import DEFICITS, SQRT2, Checker, write_csv, bump_nu2


def s_odd(sigma, seed):
    u, v = DEFICITS[seed](sigma)
    return 4 * SQRT2 / math.sqrt((2.0 - u) * (2.0 + v))


WORKED = {0.10: 2.733634, 0.20: 2.455299, 0.30: 2.022547, 0.50: 1.003032}
PROFILE = {0.02: (2.824622, 2.825513), 0.05: (2.804660, 2.810292),
           0.10: (2.733634, 2.756953), 0.20: (2.455299, 2.558492),
           0.30: (2.022547, 2.273129)}


def main():
    chk = Checker()
    chk("nu_2 of the bump", bump_nu2(), 0.261685568, 9)
    for s, p in WORKED.items():
        chk(f"worked test, sigma={s}", s_odd(s, "gaussian"), p)
    rows = []
    for s, (pg, pb) in PROFILE.items():
        g, b = s_odd(s, "gaussian"), s_odd(s, "bump")
        chk(f"Gaussian, sigma={s}", g, pg)
        chk(f"bump, sigma={s}", b, pb)
        rows.append([s, g, b])
    write_csv("table_profile_odd.csv", ["sigma", "half_gaussian", "bump"], rows)
    write_csv("worked_odd_half_gaussian.csv", ["sigma", "S_odd"],
              [[s, s_odd(s, "gaussian")] for s in WORKED])
    return chk.report("Odd Majorana fields")


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
