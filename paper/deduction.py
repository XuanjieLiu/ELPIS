"""Close a partially observed binary operation under the selected identities."""
from itertools import product


def path_closure(observed, rules=("A", "B")):
    """Propagate known outputs along the selected identities to a fixed point."""
    if set(rules) - {"A", "B", "Mixed"}:
        raise ValueError(f"Unknown closure rule in {rules}")
    table = observed.copy()
    symbols = {symbol for (a, b), c in observed.items() for symbol in (a, b, c)}
    while True:
        expanded = table.copy()

        def complete_path(source, target):
            if source in table and None not in target:
                value = table[source]
                if expanded.setdefault(target, value) != value:
                    raise ValueError("The observed triples give conflicting deductions.")

        # Swapping b and c also visits the reverse of each order-preserving law.
        for a, b, c in product(symbols, repeat=3):
            if "A" in rules:  # (a*b)*c = (a*c)*b
                complete_path((table.get((a, b)), c), (table.get((a, c)), b))
            if "B" in rules:  # c*(b*a) = b*(c*a)
                complete_path((c, table.get((b, a))), (b, table.get((c, a))))
            if "Mixed" in rules:  # (a*b)*c = a*(b*c)
                left = (table.get((a, b)), c)
                right = (a, table.get((b, c)))
                complete_path(left, right)
                complete_path(right, left)
        if len(expanded) == len(table):
            return table
        table = expanded
