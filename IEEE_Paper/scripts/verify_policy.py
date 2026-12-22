"""Exhaustive verification of the reconciliation policy a = max(r, m).

Alert states are totally ordered: 0 none < 1 warning < 2 critical (gas sweeps)
and, for the full display, review < warning < fault < danger < critical.
Run:  python scripts/verify_policy.py
"""
from itertools import product

def policy(r, m):          # displayed severity; no language-worker argument exists
    return max(r, m)

def flag(r, m):            # implemented disagreement flag d = 1[m < a]
    return int(m < policy(r, m))

def check(levels):
    n = 0
    for r, m in product(levels, repeat=2):
        a = policy(r, m); n += 1
        assert a >= r, ("rule alert suppressed", r, m)            # P1 no suppression of rule
        assert a >= m, ("model alert suppressed", r, m)           # P1 no suppression of model
        assert a in (r, m), ("invented severity", r, m)           # P2 value comes from a source
        assert a == policy(m, r), ("not symmetric", r, m)         # P3 symmetry
        assert flag(r, m) == int(r > m), ("flag semantics", r, m) # P4 flag marks only r > m
        for r2 in levels:                                         # P5 monotone in each input
            if r2 >= r: assert policy(r2, m) >= a
        for m2 in levels:
            if m2 >= m: assert policy(r, m2) >= a
    return n

if __name__ == "__main__":
    for name, lv in (("gas sweep (3 states)", range(3)), ("full display (5 states)", range(5))):
        print(f"{name}: {check(lv)} input pairs, properties P1-P5 hold")
    # grid check: displayed >= rule for every injected methane and CO value
    ch4_rule = lambda c: 2 if c >= 5000 else (1 if c > 1000 else 0)
    co_rule = lambda c: 2 if c >= 50 else (1 if c >= 25 else 0)
    for g, rule, grid in (("CH4", ch4_rule, range(0, 10001, 100)), ("CO", co_rule, range(0, 101))):
        for c in grid:
            r = rule(c)
            for m in range(3):
                assert policy(r, m) >= r
        print(f"{g}: {len(list(grid))} grid points, displayed >= rule for every model output")
