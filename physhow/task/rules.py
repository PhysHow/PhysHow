"""Formulas over a task's predicates, and the rules of `:constraints` read frame by frame.

A formula is `("and", *parts)`, `("or", *parts)`, `("not", f)`, `("imply", a, b)`, or an
atom `(<predicate>, *objects)`.  A rule is `(always A)`: A holds in every frame.  The first
frame where A does not hold breaks the rule.
"""

from dataclasses import dataclass


def truth(predicates, s):
    """Atom -> bool on state `s`, each atom computed at most once."""
    cache = {}

    def atom(a):
        if a not in cache:
            cache[a] = bool(predicates[a[0]](s, *a[1:]))
        return cache[a]
    return atom


def text(terms):
    """A formula or atom as written."""
    return terms if isinstance(terms, str) else f"({' '.join(map(text, terms))})"


def atoms(formula):
    """The atoms of `formula`."""
    head, *parts = formula
    if head in ("and", "or", "not", "imply"):
        return set().union(*map(atoms, parts))
    return {formula}


def holds(formula, atom):
    """Whether `formula` holds where `atom` says which atoms do."""
    head, *parts = formula
    if head == "and":
        return all(holds(part, atom) for part in parts)
    if head == "or":
        return any(holds(part, atom) for part in parts)
    if head == "not":
        return not holds(parts[0], atom)
    if head == "imply":
        return not holds(parts[0], atom) or holds(parts[1], atom)
    return atom(formula)


def failing(formula, atom, positive=True):
    """The literals, as written, whose reading keeps `formula` from holding (from failing
    where not `positive`)."""
    head, *parts = formula
    if head == "not":
        return failing(parts[0], atom, not positive)
    if head == "imply":
        return failing(("or", ("not", parts[0]), parts[1]), atom, positive)
    if head in ("and", "or"):
        return [] if holds(formula, atom) == positive else [
            literal for part in parts for literal in failing(part, atom, positive)]
    if atom(formula) == positive:
        return []
    return [text(formula) if positive else f"(not {text(formula)})"]


@dataclass(frozen=True)
class Rule:
    formula: tuple           # A of (always A)
    text: str                # the rule as the task writes it


def broken(rules, atom):
    """The rules, as written, whose formula does not hold where `atom` reads a frame."""
    return [rule.text for rule in rules if not holds(rule.formula, atom)]
