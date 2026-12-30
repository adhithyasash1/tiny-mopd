"""Checkpoint a full model at a time. Each call gets prompts only, never solutions."""

import json
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .cases import VIEWS, Case, audit, validate
from .records import CHECKPOINTS, Checkpoint, Response, digest
from .score import Predictions, Report, analyze

Infer = Callable[[Checkpoint, list[str]], list[Response]]
Mode = Literal["fixture", "development", "locked"]
TOKEN_LIMIT = 32
TORCH = "2.10.0"
TRANSFORMERS = "5.12.1"
BATCH_SIZE = 16


class Batch(BaseModel):
    """Any change to data, checkpoint or decoding settings invalidates cached outputs."""

    model_config = ConfigDict(extra="forbid", strict=True)
    manifest_hash: str
    revision: str
    responses: list[Response]
    wall_seconds: float


def manifest(cases: list[Case], mode: Mode) -> str:
    """Keep the private answer recipe local. The list order defines row identity."""
    validate(cases)
    if any(f"-{mode}-" not in case.group for case in cases):
        raise ValueError("Cases do not belong to this run mode")
    # Pin the literal prompts and answer policy too. Changing wording invalidates the lock.
    fingerprints = [
        digest(json.dumps(case.problem.render(view))) for case in cases for view in VIEWS
    ]
    data = {
        "prompt_and_answer_hashes": fingerprints,
        "runtime": {"torch": TORCH, "transformers": TRANSFORMERS, "batch_size": BATCH_SIZE},
        "schema": 1, "mode": mode, "models": [asdict(model) for model in CHECKPOINTS],
        "views": VIEWS, "cases": [asdict(case) for case in cases],
        "tokens": TOKEN_LIMIT, "temperature": 0, "thinking": False,
        "families_and_branches": audit({mode: cases}),
    }
    return json.dumps(data, sort_keys=True, indent=2)


def freeze(directory: Path, contents: str) -> str:
    """Refuse to mix outputs from two different manifests in the same directory."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / "manifest.json"
    if not path.exists():
        with path.open("x") as stream:
            stream.write(contents)
    if path.read_text() != contents:
        raise ValueError("Manifest changed. Choose a new run directory.")
    return digest(contents)


def load_batch(path: Path, model: Checkpoint, fingerprint: str) -> Batch:
    """Check identity and validate every saved field before trusting a resume."""
    batch = Batch.model_validate_json(path.read_bytes())
    if batch.revision != model.revision or batch.manifest_hash != fingerprint:
        raise ValueError(f"Wrong revision or manifest in {path.name}")
    return batch


def capture(directory: Path, model: Checkpoint, cases: list[Case], fingerprint: str, infer: Infer) -> None:
    """Store one complete checkpoint atomically, including its measured elapsed time."""
    path = directory / f"{model.name}.json"
    if path.exists():
        raise FileExistsError(f"Already captured {model.name}")
    prompts = [case.problem.render(view)[0] for case in cases for view in VIEWS]
    started = time.monotonic()
    responses = infer(model, prompts)
    for prompt, response in zip(prompts, responses, strict=True):
        if response.prompt_hash != digest(prompt):
            raise ValueError(f"Response order mismatch for {model.name}")
    batch = Batch(
        manifest_hash=fingerprint, revision=model.revision, responses=responses,
        wall_seconds=time.monotonic() - started,
    )
    # An interrupted write leaves only a partial file, never a valid checkpoint.
    temporary = path.with_suffix(".partial")
    temporary.write_text(batch.model_dump_json())
    temporary.replace(path)


def run(directory: Path, mode: Mode, cases: list[Case], infer: Infer | None = None) -> Report:
    """Resume completed models. Omitting the inference function enforces offline replay."""
    fingerprint = freeze(directory, manifest(cases, mode))
    keys = [(case.identifier, view) for case in cases for view in VIEWS]
    predictions: Predictions = {}
    for model in CHECKPOINTS:
        path = directory / f"{model.name}.json"
        if not path.exists():
            if infer is None:
                raise FileNotFoundError(f"Missing {path.name}. Offline replay cannot infer.")
            capture(directory, model, cases, fingerprint, infer)
        batch = load_batch(path, model, fingerprint)
        for key, response in zip(keys, batch.responses, strict=True):
            predictions[model.name, *key] = response
    return analyze(cases, predictions)


def mock_inference(model: Checkpoint, prompts: list[str]) -> list[Response]:
    """Exercise the wire format without weights, network access or answer-key access."""
    return [
        Response(
            text=f"fixture:{model.name}", finish="stop", prompt_hash=digest(prompt),
            rendered_hash=digest(prompt), input_tokens=0, output_tokens=0, batch_seconds=0,
        )
        for prompt in prompts
    ]
