"""An asset program's parameters and their ranges, read from `-- <params json> <out dir>` on
Blender's command line; undeclared values take their defaults.

    p = fa.parameters(kind=fa.Choice(("a", "b"), "a"),
                      width=fa.Length(0.4, 1.2, 0.8),
                      height=fa.Depends("kind", a=fa.Length(0.7, 0.9, 0.8), b=fa.Length(0.3, 0.9, 0.7)),
                      count=fa.Count(1, 2, 1))
"""

import json
import sys
from dataclasses import dataclass
from types import SimpleNamespace


@dataclass(frozen=True)
class Length:
    min: float
    max: float
    default: float

    def __post_init__(self):
        assert self.min <= self.default <= self.max, f"a length's default {self.default} is outside [{self.min}, {self.max}]"

    def check(self, name, value):
        assert isinstance(value, (int, float)) and not isinstance(value, bool) and self.min <= value <= self.max, \
            f"parameter {name} = {value!r} is outside [{self.min}, {self.max}]"
        return float(value)


@dataclass(frozen=True)
class Count:
    min: int
    max: int
    default: int

    def __post_init__(self):
        assert self.min <= self.default <= self.max, f"a count's default {self.default} is outside [{self.min}, {self.max}]"

    def check(self, name, value):
        assert isinstance(value, int) and not isinstance(value, bool) and self.min <= value <= self.max, \
            f"parameter {name} = {value!r} is no integer in [{self.min}, {self.max}]"
        return value


@dataclass(frozen=True)
class Choice:
    values: tuple
    default: str

    def __post_init__(self):
        assert self.values and len(set(self.values)) == len(self.values) and self.default in self.values, \
            f"a choice is distinct values and one of them its default, not {self.values}, {self.default!r}"

    def check(self, name, value):
        assert value in self.values, f"parameter {name} = {value!r} is none of {list(self.values)}"
        return value


class Depends:
    """A length or count whose range is one per value of the choice `on`."""

    def __init__(self, on, **ranges):
        assert ranges and all(isinstance(one, (Length, Count)) for one in ranges.values()), \
            "a dependent parameter is a Length or a Count for each value of its choice"
        assert len({type(one) for one in ranges.values()}) == 1, "a dependent parameter is of one kind in every range"
        self.on, self.ranges = on, ranges


def arguments():
    """`(params, out_dir)` from what follows `--` on Blender's command line."""
    assert "--" in sys.argv, "the program takes `-- <params json> <out dir>`"
    rest = sys.argv[sys.argv.index("--") + 1:]
    assert len(rest) == 2, f"the program takes `-- <params json> <out dir>`, not {rest}"
    return json.loads(rest[0]), rest[1]


def parameters(**declared):
    """The values of this run, a namespace by parameter name; begins the asset."""
    from . import model

    given, out_dir = arguments()
    unknown = set(given) - set(declared)
    assert not unknown, f"unknown parameters {sorted(unknown)}; the program declares {sorted(declared)}"
    values = {}
    for name, kind in declared.items():
        if isinstance(kind, Depends):
            continue
        values[name] = kind.check(name, given.get(name, kind.default))
    for name, kind in declared.items():
        if not isinstance(kind, Depends):
            continue
        choice = declared.get(kind.on)
        assert isinstance(choice, Choice) and set(kind.ranges) == set(choice.values), \
            f"parameter {name} depends on {kind.on}, which is no choice with exactly the values {sorted(kind.ranges)}"
        chosen = kind.ranges[values[kind.on]]
        values[name] = chosen.check(name, given.get(name, chosen.default))
    model.start(out_dir)
    return SimpleNamespace(**values)
