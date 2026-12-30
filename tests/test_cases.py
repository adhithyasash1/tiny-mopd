"""Verify the public case generator against hand-calculated answers."""

from unittest import TestCase

from tinymopd.cases import SPLITS, VIEWS, Problem, audit, generate, siblings, validate


class CaseTests(TestCase):
    """Check the seven views and split boundaries without a model."""

    def test_split_overlap(self) -> None:
        """Instruction-only prompts previously collided at 32 groups."""
        audit({split: generate(split, 32) for split in SPLITS})

    def test_worked_shipment(self) -> None:
        """Reproduce the PRD example, including the arithmetic bypass in CI."""
        problem = Problem((4, 7, 3, 6), "reverse", "multiply", 9, "at least", 25)
        answers = [problem.render(view)[1] for view in VIEWS]
        self.assertEqual(answers, ["3", "27", "HOLD-27", "27", "SEND-3", "HOLD-27", "HOLD-27"])
        self.assertNotIn("27", problem.render("CMI")[0])
        self.assertNotIn("Multiply", problem.render("CI")[0])
        with self.assertRaises(ValueError):
            problem.render("unknown")

    def test_boundary(self) -> None:
        """Both rule families include equality and reject the opposite side."""
        for rule in ("at most", "at least"):
            low, high = ("HOLD-9", "SEND-11") if rule == "at most" else ("SEND-9", "HOLD-11")
            problem = Problem(
                (4, 7, 3, 6), "slice", "add", 3, "at most" if rule == "at most" else "at least", 10,
            )
            self.assertEqual(problem.trace()[1], 7)
            self.assertEqual([problem.label(x) for x in (9, 10, 11)], [low, "HOLD-10", high])
            family = siblings("example", problem)
            self.assertTrue(all(c.problem.render("CMI")[1] != "HOLD-10" for c in family[1:]))

    def test_repeatability(self) -> None:
        """Adding later groups must leave the pilot prefix unchanged."""
        cases = generate("fixture", 4)
        self.assertEqual(cases, generate("fixture", 8)[:len(cases)])
        with self.assertRaises(ValueError):
            validate(cases * 2)
        with self.assertRaises(ValueError):
            audit({"development": cases, "locked": cases})
