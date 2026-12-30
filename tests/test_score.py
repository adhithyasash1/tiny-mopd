"""Exercise known successes, failures and missing data without loading weights."""

from itertools import product
from unittest import TestCase

from tinymopd.cases import VIEWS, Case, generate
from tinymopd.records import CHECKPOINTS, Response, digest
from tinymopd.score import Predictions, analyze, score_case


def expected_rows(cases: list[Case]) -> Predictions:
    """Build a perfect answer fixture solely for testing the scorer."""
    rows: Predictions = {}
    for case in cases:
        for view in VIEWS:
            prompt, answer = case.problem.render(view)
            for model in CHECKPOINTS:
                rows[model.name, case.identifier, view] = Response(
                    text=answer, finish="stop", prompt_hash=digest(prompt),
                    rendered_hash=digest(prompt), input_tokens=0, output_tokens=0, batch_seconds=0,
                )
    return rows


class ScoreTests(TestCase):
    """Prove paired statistics and strict scoring on hand-controlled outputs."""

    def test_all_sixteen_patterns(self) -> None:
        """Only the three component bits determine eligibility."""
        case = generate("fixture", 1)[0]
        for bits in product((False, True), repeat=4):
            rows = expected_rows([case])
            for view, passed in zip(("C", "M", "I", "CMI"), bits, strict=True):
                key = "base", case.identifier, view
                if not passed:
                    rows[key] = rows[key].model_copy(update={"text": rows[key].text + " extra"})
            result = score_case("base", case, rows)
            self.assertEqual(result.eligible, all(bits[:3]))
            self.assertEqual(result.joint, int(bits[3]))

    def test_grouped_effect(self) -> None:
        """One group gained and one tied gives +50 pp, with two independent groups."""
        cases = generate("fixture", 2)
        rows = expected_rows(cases)
        for case in cases[:4]:
            key = "base", case.identifier, "CMI"
            rows[key] = rows[key].model_copy(update={"finish": "length"})
        report = analyze(cases, rows)
        self.assertEqual((report.gained, report.lost, report.tied), (4, 0, 4))
        self.assertEqual(report.change_pp, 50)
        self.assertEqual(report.interval95_pp, (0, 100))
        self.assertEqual(report.models["base"].common.rate, 0.5)
        self.assertEqual(report, analyze(cases, rows))

    def test_empty_and_missing(self) -> None:
        """Model errors are scoreable. Absent predictions invalidate a comparison."""
        cases = generate("fixture", 1)
        rows = expected_rows(cases)
        for case in cases:
            key = "math", case.identifier, "C"
            rows[key] = rows[key].model_copy(update={"text": "?"})
        report = analyze(cases, rows)
        self.assertIsNone(report.models["math"].individual.rate)
        self.assertIsNone(report.models["base"].common.rate)
        self.assertIsNone(report.interval95_pp)
        key = "code", cases[0].identifier, "CI"
        rows[key] = rows[key].model_copy(update={"prompt_hash": "0" * 64})
        with self.assertRaisesRegex(ValueError, "Wrong input"):
            analyze(cases, rows)
        del rows[key]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            analyze(cases, rows)
