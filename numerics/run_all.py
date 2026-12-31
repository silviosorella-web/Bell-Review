"""Run every calculation, write the CSV files and compare with the review."""
import even_bilinears
import odd_majorana
import scalar_weyl

if __name__ == "__main__":
    ok = [m.main() for m in (odd_majorana, even_bilinears, scalar_weyl)]
    print("ALL CHECKS PASSED" if all(ok) else "SOME CHECKS FAILED")
    raise SystemExit(0 if all(ok) else 1)
