"""Local entry points. Only the explicit paid command opens a Modal app."""

import argparse
import asyncio
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from .cases import generate
from .records import CHECKPOINTS, Checkpoint, Response, digest
from .runner import capture, freeze, manifest, mock_inference, run


def smoke() -> None:
    """Check all 42 model/view combinations per fixture and deterministic replay."""
    cases = generate("fixture", 2)
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        report = run(directory, "fixture", cases, mock_inference)
        if report != run(directory, "fixture", cases):
            raise RuntimeError("Replay changed fixture results")
        print(f"Offline smoke passed. {len(cases)} cases, 6 models, 7 views, no live inference.")


def check_budget(remaining: float, pending: int) -> None:
    """Reserve for cold starts and full timeouts before allowing any work."""
    # $0.35 per invocation allows for 780 seconds of L4, CPU and RAM plus margin.
    # The account cap remains authoritative. Recheck prices and usage before approval.
    if not 0 < remaining <= 5 or pending * 0.35 > remaining:
        raise ValueError("Remaining M1 budget cannot cover this run. Review the forecast.")


def paid_inference(model: Checkpoint, prompts: list[str]) -> list[Response]:
    """Submit a single model and record wall time even if it fails."""
    from .worker import generate_answers

    started = time.monotonic()
    try:
        return generate_answers.remote(model, prompts)
    finally:
        seconds = time.monotonic() - started
        print(f"{model.name}: {seconds:.2f} seconds elapsed. Reconcile against Modal billing.")


def paid(directory: Path, split: Literal["development", "locked"], groups: int,
         approved_hash: str, remaining: float) -> None:
    """Require a reviewed manifest and an explicit credit allowance for every launch."""
    from .account import SERVER, credentials

    cases = generate(split, groups)
    contents = manifest(cases, split)
    if approved_hash != digest(contents) or (directory / "manifest.json").read_text() != contents:
        raise ValueError("Prepare and review this exact manifest before authorizing inference.")
    pending = sum(not (directory / f"{model.name}.json").exists() for model in CHECKPOINTS)
    if not pending:
        raise ValueError("Already complete. Use replay instead.")
    # Profile the first development checkpoint separately before scaling to all six.
    profile = split == "development" and pending == len(CHECKPOINTS)
    check_budget(remaining, 1 if profile else pending)
    # Authenticate on the host. No key is passed to the remote function or its image.
    os.environ["MODAL_SERVER_URL"] = SERVER
    os.environ["MODAL_TOKEN_ID"], os.environ["MODAL_TOKEN_SECRET"] = credentials(Path(".env"))
    from .worker import app

    with app.run():
        if profile:
            capture(directory, CHECKPOINTS[0], cases, approved_hash, paid_inference)
            print("Base profile saved. Review costs and outputs before continuing.")
            return
        run(directory, split, cases, paid_inference)


def main() -> None:
    """Keep offline fixtures, account verification and paid runs separate."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke", help="Exercise fixtures and offline replay")
    commands.add_parser("check", help="Verify .env with Modal without starting an app")
    for name in ("prepare", "replay", "paid"):
        command = commands.add_parser(name)
        command.add_argument("split", choices=("development", "locked"))
        command.add_argument("groups", type=int)
        if name == "paid":
            command.add_argument("--approve-manifest", required=True)
            command.add_argument("--remaining-m1-usd", required=True, type=float)
    args = parser.parse_args()
    if args.command == "smoke":
        smoke()
        return
    if args.command == "check":
        from .account import verify

        asyncio.run(verify(Path(".env")))
        return
    directory = Path("runs") / args.split
    if args.command == "paid":
        paid(directory, args.split, args.groups, args.approve_manifest, args.remaining_m1_usd)
        return
    cases = generate(args.split, args.groups)
    if args.command == "prepare":
        print(freeze(directory, manifest(cases, args.split)))
        return
    report = run(directory, args.split, cases)
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
