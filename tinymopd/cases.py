"""Generate related problems without evaluating Python supplied by a model."""

from collections import Counter
from dataclasses import dataclass, replace
from random import Random
from typing import Literal

VIEWS = ("C", "M", "I", "CM", "CI", "MI", "CMI")
Split = Literal["fixture", "development", "locked", "reserve"]
SPLITS: tuple[Split, ...] = ("fixture", "development", "locked", "reserve")


@dataclass(frozen=True)
class Problem:
    """A trusted three-step recipe shared by all seven prompts."""

    numbers: tuple[int, int, int, int]
    code: Literal["reverse", "slice", "rotate"]
    math: Literal["add", "multiply"]
    operand: int
    rule: Literal["at least", "at most"]
    threshold: int

    def trace(self) -> tuple[str, int]:
        """Render the code and read its answer directly from the original tuple."""
        start = f"items = {list(self.numbers)}\n"
        if self.code == "reverse":
            return start + "items.reverse()\nprint(items[1])", self.numbers[2]
        if self.code == "slice":
            return start + "print(items[1::2][0])", self.numbers[1]
        return start + "print((items[1:] + items[:1])[-1])", self.numbers[0]

    def calculate(self, value: int) -> int:
        """Apply the arithmetic operation to the previous stage."""
        if self.math == "multiply":
            return value * self.operand
        return value + self.operand

    def label(self, value: int) -> str:
        """Apply the inclusive threshold and keep the number in the answer."""
        hold = value >= self.threshold
        if self.rule == "at most":
            hold = value <= self.threshold
        return f"{'HOLD' if hold else 'SEND'}-{value}"

    def render(self, view: str) -> tuple[str, str]:
        """Supply an intermediate value only when its producing stage is absent."""
        if view not in VIEWS:
            raise ValueError(f"Unknown view {view}")
        snippet, traced = self.trace()
        value = traced if "C" in view or "M" in view else self.calculate(traced)
        parts = [f"Start with {value}."]
        if "C" in view:
            parts = [f"Start with the integer printed by this Python code:\n{snippet}\n"]
        if "M" in view:
            operation = "Multiply by" if self.math == "multiply" else "Add"
            parts.append(f"{operation} {self.operand}.")
            value = self.calculate(value)
        if "I" in view:
            parts.append(
                f"If the result n is {self.rule} {self.threshold}, output HOLD-n. "
                "Otherwise output SEND-n. Replace n with the decimal result."
            )
            answer = self.label(value)
        else:
            parts.append("Output the result as a decimal integer.")
            answer = str(value)
        parts.append("Return only the requested output.")
        return "\n".join(parts), answer


@dataclass(frozen=True)
class Case:
    """Identify related cases so analysis can resample them together."""
    group: str
    variant: str
    problem: Problem

    @property
    def identifier(self) -> str:
        """Give every sibling its own stable recording key."""
        return f"{self.group}-{self.variant}"

    @property
    def family(self) -> str:
        """Group cases by operations for the sensitivity analysis."""
        p = self.problem
        return f"{p.code}/{p.math}/{p.rule}"


def siblings(group: str, problem: Problem) -> list[Case]:
    """Change code, arithmetic or the rule in isolation for shortcut checks."""
    numbers = problem.numbers
    a, b, c, d = numbers
    alternate = replace(problem, numbers=(a + 1, b + 1, c + 1, d + 1))
    other_rule: Literal["at least", "at most"] = (
        "at most" if problem.rule == "at least" else "at least"
    )
    threshold = problem.threshold
    # At equality both inclusive rules pass, so move the boundary one step.
    if problem.calculate(problem.trace()[1]) == threshold:
        threshold += 1 if other_rule == "at least" else -1
    return [
        Case(group, "original", problem),
        Case(group, "code", alternate),
        Case(group, "math", replace(problem, operand=problem.operand + 1)),
        Case(group, "rule", replace(problem, rule=other_rule, threshold=threshold)),
    ]


def candidate(split: Split, index: int, rng: Random) -> Problem:
    """Vary operations independently and reserve rotation for unseen code."""
    a, b, c, d = rng.sample(range(2, 501), 4)
    code: Literal["reverse", "slice", "rotate"] = "reverse" if index % 2 else "slice"
    if split == "reserve":
        code = "rotate"
    problem = Problem(
        (a, b, c, d), code, "add" if (index // 2) % 2 else "multiply",
        rng.randint(2, 199), "at least" if (index // 4) % 2 else "at most", 0,
    )
    # Put some boundaries near the raw trace so CI also exercises both branches.
    value = problem.trace()[1]
    pivot = value if index % 3 == 0 else problem.calculate(value)
    return replace(problem, threshold=pivot + (index // 3) % 3 - 1)


def generate(split: Split, groups: int, seed: int = 42) -> list[Case]:
    """Interleave splits so increasing the group count preserves earlier cases."""
    if split not in SPLITS or not 1 <= groups <= 500:
        raise ValueError("Choose a known split and 1 to 500 independent groups")
    cases: list[Case] = []
    seen: set[str] = set()
    for index in range(groups):
        for partition in SPLITS:
            group = f"v1-{seed}-{partition}-{index}"
            rng = Random(group)
            # Separate seeds alone cannot prevent collisions on shorter views.
            for _ in range(200):
                family = siblings(group, candidate(partition, index, rng))
                prompts = {c.problem.render(v)[0] for c in family for v in VIEWS}
                if seen.isdisjoint(prompts):
                    seen.update(prompts)
                    break
            else:
                raise ValueError(f"Could not isolate {group}. Reduce the group count.")
            if partition == split:
                cases.extend(family)
    validate(cases)
    return cases


def validate(cases: list[Case]) -> None:
    """Reject ambiguous identities and arithmetic that does no work."""
    if not cases or len({case.identifier for case in cases}) != len(cases):
        raise ValueError("Empty cases or duplicate case IDs")
    for case in cases:
        value = case.problem.trace()[1]
        if value == case.problem.calculate(value):
            raise ValueError(f"Degenerate arithmetic in {case.identifier}")


def audit(splits: dict[Split, list[Case]]) -> dict[str, int]:
    """Count operation coverage and rule outcomes, failing on split leakage."""
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    for split, cases in splits.items():
        validate(cases)
        prompts: set[str] = set()
        for case in cases:
            counts[f"{split}/{case.family}"] += 1
            for view in VIEWS:
                text, expected = case.problem.render(view)
                prompts.add(text)
                if "I" in view:
                    counts[f"{split}/{view}/{expected.split('-')[0]}"] += 1
        if seen.intersection(prompts):
            raise ValueError(f"Repeated prompts across splits at {split}")
        seen.update(prompts)
    return dict(counts)
