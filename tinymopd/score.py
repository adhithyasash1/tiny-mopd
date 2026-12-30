"""Paired evaluation. Never count different views of one problem as independent."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random

from .cases import VIEWS, Case, validate
from .records import CHECKPOINTS, Response, digest

Predictions = dict[tuple[str, str, str], Response]


@dataclass(frozen=True)
class Outcome:
    """One checkpoint on all views of one case."""

    passed: frozenset[str]

    @property
    def eligible(self) -> bool:
        """Did the checkpoint solve each of the three standalone questions?"""
        return self.passed.issuperset(("C", "M", "I"))

    @property
    def joint(self) -> int:
        """An exact three-step solve counts once."""
        return int("CMI" in self.passed)


def score_case(model: str, case: Case, predictions: Predictions) -> Outcome:
    """Reject incomplete or mismatched records. Truncations count as incorrect."""
    passed = set()
    for view in VIEWS:
        key = model, case.identifier, view
        response = predictions.get(key)
        if response is None:
            raise ValueError(f"Missing prediction for {key}")
        prompt, expected = case.problem.render(view)
        if response.prompt_hash != digest(prompt):
            raise ValueError(f"Wrong input for {key}")
        if response.finish == "stop" and response.text.strip() == expected:
            passed.add(view)
    return Outcome(frozenset(passed))


@dataclass(frozen=True)
class Counts:
    """Expose small denominators instead of silently converting them to zero."""

    successes: int
    eligible: int

    @property
    def rate(self) -> float | None:
        """Return an undefined rate if no cases qualify."""
        return self.successes / self.eligible if self.eligible else None


@dataclass(frozen=True)
class Summary:
    """One row of the six-model report, with fractions on a 0 to 1 scale."""

    accuracy: dict[str, float]
    individual: Counts
    common: Counts


@dataclass(frozen=True)
class Report:
    """The primary contrast is standard MOPD minus base in percentage points."""

    models: dict[str, Summary]
    gained: int
    lost: int
    tied: int
    change_pp: float
    interval95_pp: tuple[float, float] | None
    family_change_pp: dict[str, float]


def interval(groups: list[int], size: int) -> tuple[float, float] | None:
    """Resample equal-sized sibling groups with a fixed seed for repeatability."""
    if len(groups) < 2:
        return None
    rng = Random(42)
    draws = sorted(100 * sum(rng.choices(groups, k=len(groups))) / size for _ in range(10_000))
    return draws[250], draws[9749]


def summarize(rows: list[Outcome], common: list[int]) -> Summary:
    """Report eligibility for this checkpoint and for the same subset across all six."""
    eligible = [row for row in rows if row.eligible]
    return Summary(
        {view: sum(view in row.passed for row in rows) / len(rows) for view in VIEWS},
        Counts(sum(row.joint for row in eligible), len(eligible)),
        Counts(sum(rows[i].joint for i in common), len(common)),
    )


def analyze(cases: list[Case], predictions: Predictions) -> Report:
    """Compare identical cases, preserving siblings in the confidence interval."""
    validate(cases)
    if len(predictions) != len(cases) * len(CHECKPOINTS) * len(VIEWS):
        raise ValueError("Incomplete or unexpected prediction matrix")
    rows: dict[str, list[Outcome]] = {}
    for model in CHECKPOINTS:
        rows[model.name] = [score_case(model.name, case, predictions) for case in cases]
    common = [i for i in range(len(cases)) if all(row[i].eligible for row in rows.values())]
    sizes = Counter(case.group for case in cases)
    if len(set(sizes.values())) != 1:
        raise ValueError("Bootstrap requires equal-sized groups")
    groups: Counter[str] = Counter()
    families: dict[str, list[int]] = defaultdict(list)
    differences = []
    for i, case in enumerate(cases):
        delta = rows["mopd"][i].joint - rows["base"][i].joint
        groups[case.group] += delta
        families[case.family].append(delta)
        differences.append(delta)
    return Report(
        {name: summarize(values, common) for name, values in rows.items()},
        differences.count(1), differences.count(-1), differences.count(0),
        100 * sum(differences) / len(cases),
        interval(list(groups.values()), len(cases)),
        {name: 100 * sum(values) / len(values) for name, values in families.items()},
    )
