"""Test interruption, replay and authorization without contacting any service."""

import asyncio
import io
from contextlib import redirect_stdout
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import AsyncMock, patch

import modal

from tinymopd.__main__ import check_budget, paid
from tinymopd.account import credentials, verify
from tinymopd.cases import generate
from tinymopd.records import CHECKPOINTS, Checkpoint, Response
from tinymopd.runner import freeze, manifest, mock_inference, run
from tinymopd.worker import completion


class RunnerTests(TestCase):
    """Exercise the public runner with a temporary output directory."""

    def setUp(self) -> None:
        """No test reads a personal credential file or a real result."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cases = generate("fixture", 2)

    def test_revisions(self) -> None:
        """A moving branch or accidental model reuse breaks the comparison."""
        self.assertEqual(len({m.repository for m in CHECKPOINTS}), 6)
        for model in CHECKPOINTS:
            self.assertIsNotNone(re.fullmatch("[0-9a-f]{40}", model.revision))

    def test_resume(self) -> None:
        """A failed third model must leave two reusable, complete records."""
        calls: list[str] = []

        def interrupted(model: Checkpoint, prompts: list[str]) -> list[Response]:
            """Fail once at the external inference boundary."""
            calls.append(model.name)
            if len(calls) == 3:
                raise TimeoutError
            return mock_inference(model, prompts)

        with self.assertRaises(TimeoutError):
            run(self.root, "fixture", self.cases, interrupted)
        with self.assertRaises(FileNotFoundError):
            run(self.root, "fixture", self.cases)
        report = run(self.root, "fixture", self.cases, interrupted)
        self.assertEqual(len(calls), 7)
        self.assertEqual(calls[2], calls[3])
        self.assertEqual(report, run(self.root, "fixture", self.cases))
        with self.assertRaisesRegex(ValueError, "Manifest changed"):
            run(self.root, "fixture", self.cases[::-1], interrupted)

    def test_bad_batches(self) -> None:
        """Empty or reordered responses must never become completed checkpoints."""
        with self.assertRaises(ValueError):
            run(self.root, "fixture", self.cases, lambda model, prompts: [])
        with self.assertRaisesRegex(ValueError, "order mismatch"):
            run(self.root, "fixture", self.cases, lambda m, p: mock_inference(m, p[::-1]))
        self.assertFalse((self.root / "base.json").exists())

    def test_paid_guard(self) -> None:
        """Reject altered manifests and invalid spend before touching Modal."""
        with self.assertRaisesRegex(ValueError, "manifest"):
            paid(self.root, "development", 2, "stale", 5)
        for amount in (float("nan"), -1, 0.5, 5.01):
            with self.assertRaises(ValueError):
                check_budget(amount, 6)
        check_budget(5, 6)

    def test_profile_stops_after_base(self) -> None:
        """Exercise both approval gates without real credentials or a remote app."""
        cases = generate("development", 1)
        fingerprint = freeze(self.root, manifest(cases, "development"))
        with (
            patch.dict("os.environ", {}),
            patch("tinymopd.account.credentials", return_value=("test-id", "test-secret")),
            patch("tinymopd.worker.app.run") as app_run,
            patch("tinymopd.worker.generate_answers.remote", side_effect=mock_inference) as remote,
            redirect_stdout(io.StringIO()),
        ):
            paid(self.root, "development", 1, fingerprint, 0.50)
            self.assertEqual(remote.call_count, 1)
            self.assertTrue((self.root / "base.json").exists())
            with self.assertRaises(ValueError):
                paid(self.root, "development", 1, fingerprint, 0.50)
            self.assertEqual(app_run.call_count, 1)
            paid(self.root, "development", 1, fingerprint, 4.50)
            self.assertEqual(remote.call_count, 6)
        self.assertEqual(len(run(self.root, "development", cases).models), 6)

    def test_padding_and_cap(self) -> None:
        """A final stop at the length cap still represents a complete answer."""
        self.assertEqual(completion([4, 5, 9, 0, 0], {9}), ([4, 5, 9], True))
        self.assertEqual(completion([4, 9], {9}), ([4, 9], True))
        self.assertEqual(completion([4, 5], {9}), ([4, 5], False))

    def test_auth(self) -> None:
        """Validate permissions and separate failed authentication from a timeout."""
        path = self.root / ".env"
        path.write_text("MODAL_TOKEN_ID=fixture\nMODAL_TOKEN_SECRET=example\n")
        path.chmod(0o644)
        with self.assertRaises(PermissionError):
            credentials(path)
        path.chmod(0o600)
        with patch("modal.Client.verify") as remote:
            remote.aio = AsyncMock(side_effect=modal.exception.AuthError)
            with self.assertRaisesRegex(SystemExit, "rejected"):
                asyncio.run(verify(path))
        with patch("modal.Client.verify") as remote:
            remote.aio = AsyncMock(side_effect=TimeoutError)
            with self.assertRaisesRegex(SystemExit, "unknown"):
                asyncio.run(verify(path))
        output = io.StringIO()
        with patch("modal.Client.verify") as remote, redirect_stdout(output):
            remote.aio = AsyncMock()
            asyncio.run(verify(path))
            self.assertNotIn("example", output.getvalue())
            self.assertNotIn("fixture", output.getvalue())
        path.write_text("MODAL_TOKEN_SECRET=example\n")
        with self.assertRaises(ValueError):
            credentials(path)
