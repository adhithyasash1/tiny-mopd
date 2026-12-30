# Tiny-MOPD

Can a model trace a program, do arithmetic and apply a rule in the same answer?
[PRD #7](https://github.com/adhithyasash1/tiny-mopd/issues/7) defines the baseline and the later research questions.

## Local checks

Run from this directory with Python 3.12 or 3.13. Install `requirements.txt` in an isolated environment if needed.
The laptop needs neither PyTorch nor a GPU.

```sh
python3 -m unittest discover -v
python3 -m tinymopd smoke
```

The smoke command sends eight fixture cases through six simulated checkpoints and seven views.
It records 336 placeholder responses in a temporary directory and verifies offline replay.
Their scores carry no research meaning. Tests also use hand-checked answers to validate actual scoring.

The separate read-only account check uses the Modal SDK handshake.
Keep `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` in an owner-only, Git-ignored `.env` here.
Never paste them in logs or issue comments.

```sh
python3 -m tinymopd check
```

Success verifies authentication only. A connection failure leaves the token status unknown.
The command never starts a Modal app or checks available credits.

## How a case works

Reverse the list `[4, 7, 3, 6]` and take index 1. Multiply that number by 9.
For a value of at least 25 return HOLD followed by a hyphen and the number. Otherwise use SEND.

| View | Input and operation | Exact output |
|---|---|---|
| C | Trace the list operation | 3 |
| M | Multiply 3 by 9 | 27 |
| I | Apply the rule to 27 | HOLD-27 |
| CM | Trace and multiply | 27 |
| CI | Apply the rule directly to the trace | SEND-3 |
| MI | Multiply 3 by 9 and apply the rule | HOLD-27 |
| CMI | Trace, multiply and apply the rule | HOLD-27 |

Every view uses a fresh prompt. CI skips multiplication. Code tracing tests a limited aspect of programming.
Only trusted generator logic computes answers. No Python from the model is executed.

## Where to read the code

1. `tinymopd/cases.py` constructs a case and three variants. It keeps groups together and rejects repeated prompts across splits. Rotation is reserved for a separate structural check.
2. `tinymopd/records.py` pins all six model and tokenizer revisions and validates the response format.
3. `tinymopd/runner.py` freezes the manifest and saves an atomic batch for each model. The manifest order plus view order identifies each response. Resume reruns an interrupted model. Batch seconds are shared across its responses, so never sum them per row.
4. `tinymopd/worker.py` defines the isolated L4 worker. It sends only prompts and the selected checkpoint to Modal. Read `tests/test_worker.py` for the simulated GPU call.
5. `tinymopd/score.py` compares standard MOPD with the base on identical CMI cases. Positive percentage points mean the student solved more. The 95% interval resamples sibling groups 10,000 times. It cannot estimate variation between training runs.

Strict scoring ignores outer whitespace only. Truncations fail even when the text appears correct.
Missing results invalidate the comparison. Conditional counts report joint successes among cases where all three components pass.
A zero denominator means unavailable. The common subset requires all six models to pass the components.

## Later operation

No live run is part of setup. The following describes the interface for a separately approved run.

- `prepare SPLIT GROUPS` freezes a private manifest under `runs/` and prints its approval hash. Choose development or locked. Each group gives four related cases. Tune on development only.
- Before spending, confirm the workspace, available credits, current rates and limits. Budget $0.50 for initial profiling within $5 total for M1. The run guard estimates $0.35 per pending model from the L4 timeout plus overhead. It cannot enforce an account billing limit.
- Only `paid` starts an app. It requires the same split, group count, reviewed manifest hash and remaining M1 allowance. The first development invocation stops after the base. Reconcile billed GPU, startup, host and failure costs before a separately approved continuation. A fresh invocation skips completed models. No automatic retries.
- Freeze locked evaluation only after the development review. Use `replay SPLIT GROUPS` to rebuild the JSON report locally after all six model files exist. Never use a locked result for tuning.
- Keep the run directory private. Report missing rows, timing, measured spend, specialist gains and lost joint solves for [issue #6](https://github.com/adhithyasash1/tiny-mopd/issues/6). Stop for review.

## Implementation checks

- [x] Seven-view fixture contract, seeded generator and overlap tests
- [x] Strict scorer, paired bootstrap and interrupted-run recovery
- [x] Offline six-model replay and simulated token handling
- [ ] Confirm live Modal authentication and available credit
- [ ] Verify remote image build, tokenizer rendering and checkpoint inference
- [ ] Review the development profile before collecting baseline results

The [Together AI recipe](https://github.com/togethercomputer/post-training-cookbook/blob/main/recipes/mopd/math_ifeval_game24.py)
informs the shared greedy evaluation. The [DN-MOPD release](https://huggingface.co/collections/XINLI1997/dn-mopd)
supplies the three teachers and both 80-update students. This short-answer protocol differs from the paper's sampled evaluation.
