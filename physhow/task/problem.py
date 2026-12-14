"""`task.pddl`: instruction, objects, goal and constraints, atoms bound to the environment's predicates.

    (define (problem <name>) (:instruction "<text>") (:objects a b ...) (:goal F) (:constraints C))

F joins atoms `(<predicate> <object> ...)` with `and`/`or`/`not`/`imply`; each predicate is the
top-level function of the same name in the environment's `predicates.py`.  C is one rule
`(always F)` (`physhow.task.rules`), or several under `and`; `:constraints` may be left out or
empty.
"""

from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import re

from physhow.task.rules import Rule, atoms, holds, text, truth

CONNECTIVES = {"and": None, "or": None, "not": 1, "imply": 2}
SECTIONS = {":instruction", ":objects", ":goal", ":constraints"}
_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|;[^\n]*|[()]|[^\s()";]+')


def read(source):
    """The first s-expression of `source` as nested tuples of strings; `;` starts a comment."""
    tokens = [token for token in _TOKEN.findall(source) if not token.startswith(";")]
    stack = [[]]
    for token in tokens:
        if token == "(":
            stack.append([])
        elif token == ")":
            done = tuple(stack.pop())
            stack[-1].append(done)
        else:
            stack[-1].append(json.loads(token) if token.startswith('"') else token)
    assert len(stack) == 1 and stack[0], "unbalanced parentheses"
    return stack[0][0]


@dataclass(frozen=True, eq=False)
class Task:
    name: str
    instruction: str
    objects: tuple
    goal: tuple              # formula, see `physhow.task.rules`
    rules: tuple             # `:constraints`, `Rule`s read every frame
    predicates: dict         # predicate name -> f(s, *objects) -> bool

    @classmethod
    def load(cls, path, predicates):
        """The task at `path`, its atoms bound to the functions of module `predicates`."""
        define, (_, name), *body = read(Path(path).read_text())
        assert define == "define", f"{path} is no (define (problem ...) ...)"
        sections = {section[0]: section[1:] for section in body}
        assert set(sections) <= SECTIONS, f"unknown sections {set(sections) - SECTIONS}"
        objects = sections[":objects"]
        bound = {}

        def formula(terms):
            head, *parts = terms
            if head in CONNECTIVES:
                assert CONNECTIVES[head] in (None, len(parts)), f"{text(terms)}: {head} takes {CONNECTIVES[head]}"
                return (head, *map(formula, parts))
            fn = getattr(predicates, head, None)
            assert inspect.isfunction(fn), f"{text(terms)}: no predicate {head} in {predicates.__name__}"
            assert all(part in objects for part in parts), f"{text(terms)} names an object not in :objects"
            try:
                inspect.signature(fn).bind(None, *parts)
            except TypeError as error:
                raise AssertionError(f"{text(terms)}: {error}") from None
            bound[head] = fn
            return terms

        goal = formula(sections[":goal"][0])
        rules = []
        for condition in sections.get(":constraints", ()):
            for modal in (condition[1:] if condition[0] == "and" else [condition]):
                assert modal[0] == "always" and len(modal) == 2, \
                    f"{text(modal)}: a rule is (always F); no other temporal operator is supported"
                rules.append(Rule(formula(modal[1]), text(modal)))
        return cls(name, sections[":instruction"][0], objects, goal, tuple(rules), bound)

    def truth(self, s):
        """Atom -> bool on state `s`, each atom computed at most once (`physhow.task.rules.truth`)."""
        return truth(self.predicates, s)

    def holds(self, formula, s):
        return holds(formula, self.truth(s))

    def atoms(self):
        """Every atom of the goal and the rules, as written."""
        found = atoms(self.goal).union(*(atoms(rule.formula) for rule in self.rules))
        return sorted(found, key=text)
