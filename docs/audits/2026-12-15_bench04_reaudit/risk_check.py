"""Interpret independent null-replicate counts. No repository or training dependency."""
import argparse

from scipy.stats import binomtest


def check(rows, ceiling, confidence):
    """Bonferroni simultaneous Clopper-Pearson intervals over a fixed test grid."""
    if not rows or not 0 < ceiling < 1 or not 0 < confidence < 1:
        raise ValueError("Require rows, 0 < ceiling < 1 and 0 < confidence < 1")
    if len({name for name, _, _ in rows}) != len(rows):
        raise ValueError("Each setting needs a distinct name")
    level = 1 - (1 - confidence) / len(rows)
    if level == 1:
        raise ValueError("Confidence too close to one for this grid")
    results = []
    for name, errors, total in rows:
        if not name.strip() or not 0 <= errors <= total or total < 1:
            raise ValueError("Expected NAME and 0 <= ERRORS <= TOTAL with TOTAL positive")
        ci = binomtest(errors, total).proportion_ci(confidence_level=level, method="exact")
        status = "BREACH" if ci.low > ceiling else "WITHIN" if ci.high <= ceiling else "UNRESOLVED"
        results.append((name, errors, total, ci.low, ci.high, status))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=3, action="append", required=True,
                        metavar=("NAME", "ERRORS", "TOTAL"))
    parser.add_argument("--ceiling", required=True, type=float)
    parser.add_argument("--confidence", default=.95, type=float)
    args = parser.parse_args()
    try:
        rows = [(name, int(e), int(n)) for name, e, n in args.case]
    except ValueError as err:
        parser.error(str(err))
    try:
        results = check(rows, args.ceiling, args.confidence)
    except ValueError as err:
        parser.error(str(err))
    print(f"family confidence={args.confidence:g}  cases={len(rows)}  ceiling={args.ceiling:g}")
    for name, e, n, lo, hi, status in results:
        print(f"{name}  {e}/{n}  [{lo:.6f}, {hi:.6f}]  {status}")
    if any(r[-1] == "BREACH" for r in results):
        return 1
    return 3 if any(r[-1] == "UNRESOLVED" for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
