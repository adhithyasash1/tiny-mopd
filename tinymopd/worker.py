"""GPU inference boundary. Only explicit remote calls can allocate a GPU."""

import time
from itertools import batched

import modal

from .records import CHECKPOINTS, Checkpoint, Response, digest
from .runner import BATCH_SIZE, TOKEN_LIMIT, TORCH, TRANSFORMERS

# Keep GPU dependencies off the laptop. Only the package source enters the image.
app = modal.App("tiny-mopd-m1")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"torch=={TORCH}", f"transformers=={TRANSFORMERS}", "pydantic==2.12.5")
    .add_local_python_source("tinymopd")
)


def completion(tokens: list[int], stops: set[int]) -> tuple[list[int], bool]:
    """Count the first stop token, excluding any right padding after it."""
    for index, token in enumerate(tokens):
        if token in stops:
            return tokens[:index + 1], True
    return tokens, False


@app.function(
    image=image, gpu="L4", cpu=2.0, memory=16384, max_containers=1,
    retries=0, timeout=600, startup_timeout=180, scaledown_window=2,
)
def generate_answers(model: Checkpoint, prompts: list[str]) -> list[Response]:
    """Run one pinned checkpoint. No labels, prior answers or credentials are inputs."""
    import torch
    # The local Transformers distribution ships no type stubs.
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # type: ignore[import-untyped]

    if model not in CHECKPOINTS:
        raise ValueError("Only pinned M1 checkpoints are supported")
    tokenizer = AutoTokenizer.from_pretrained(
        model.repository, revision=model.revision, padding_side="left", trust_remote_code=False,
    )
    network = AutoModelForImageTextToText.from_pretrained(
        model.repository, revision=model.revision, dtype=torch.bfloat16,
        trust_remote_code=False, use_safetensors=True,
    ).to("cuda").eval()
    stop_ids = network.generation_config.eos_token_id
    stops = {stop_ids} if isinstance(stop_ids, int) else set(stop_ids)
    answers = []
    for batch in batched(prompts, BATCH_SIZE):
        # Render independent conversations. Padding on the left keeps the last token real.
        rendered = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            )
            for prompt in batch
        ]
        inputs = tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors="pt")
        inputs = inputs.to("cuda")
        started = time.monotonic()
        with torch.inference_mode():
            output = network.generate(**inputs, max_new_tokens=TOKEN_LIMIT, do_sample=False)
        # Decoder-only generation prefixes every answer with the full padded input.
        generated = output[:, inputs["input_ids"].shape[1]:].tolist()
        elapsed = time.monotonic() - started
        lengths = inputs["attention_mask"].sum(dim=1).tolist()
        for prompt, text, length, row in zip(batch, rendered, lengths, generated, strict=True):
            tokens, stopped = completion(row, stops)
            answers.append(Response(
                text=tokenizer.decode(tokens, skip_special_tokens=True),
                finish="stop" if stopped else "length", prompt_hash=digest(prompt),
                rendered_hash=digest(text), input_tokens=length, output_tokens=len(tokens),
                batch_seconds=elapsed,
            ))
    return answers
