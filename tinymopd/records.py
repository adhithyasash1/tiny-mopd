"""Pin each checkpoint and keep answer keys outside inference requests."""

from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class Checkpoint:
    """The tokenizer and weights must come from this same immutable revision."""

    name: str
    repository: str
    revision: str


RELEASE = "XINLI1997/DN-MOPD-Qwen3.5-2B"
CHECKPOINTS = (
    Checkpoint("base", "Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
    Checkpoint("code", RELEASE + "-teacher-code", "672d5947fadcef406af832e4913b08ce7daa0bec"),
    Checkpoint("math", RELEASE + "-teacher-math", "2433fcdb07936644dc0d8ed88257e245f3b28f61"),
    Checkpoint("instruction", RELEASE + "-teacher-if", "a346839dbd6197ec849ac14e9700328ecf321e70"),
    Checkpoint("mopd", RELEASE + "-baseline-label", "391bb1c05ac6f00c2fb00d96821c5ba4653ddbd0"),
    Checkpoint("normalized", RELEASE, "dcebc1999209e58b102e5dda606005c4b9492aa1"),
)


def digest(text: str) -> str:
    """Fingerprint prompts and manifests so a changed run cannot resume silently."""
    return sha256(text.encode()).hexdigest()


class Response(BaseModel):
    """Validate the inference boundary before persisting or scoring a response."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    text: str
    finish: Literal["stop", "length"]
    prompt_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    rendered_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    batch_seconds: float = Field(ge=0, allow_inf_nan=False)
