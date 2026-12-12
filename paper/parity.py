"""Appendix A.11. Construct the alternative split from the fixed split's sum counts."""
from collections import Counter
from pathlib import Path


def comparison_splits():
    folder = Path(__file__).resolve().parents[1] / 'vision/dataset/single_style_pairs(0,20)_tripleSet/train'
    fixed = {}
    for f in folder.iterdir():
        if f.is_dir():
            a, b = map(int, f.name.split('-')[:2])
            fixed[a, b] = a+b
    full = {(a, b): a+b for a in range(21) for b in range(21-a)}
    control = {}
    for total, count in Counter(fixed.values()).items():
        eligible = [p for p in full if full[p] == total and (p[0] % 2 == 0 or p[1] % 2 == 0)]
        control.update({p: total for p in eligible[:count]})
    if len(fixed) != 68 or Counter(control.values()) != Counter(fixed.values()):
        raise ValueError("Invalid fixed or parity-control training split")
    return full, fixed, dict(sorted(control.items()))
