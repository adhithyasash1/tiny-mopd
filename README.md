# Tiny-MOPD

Can a model that learns from specialists combine skills with less practice?

You can train the base model directly on tasks that combine code, math, and instruction following.
Or you can start with a student that has already learned from three specialists.
Tiny-MOPD compares how much practice each model needs to solve new combinations.

## Try one example

This program prints the number of boxes in a shipment. Each box contains 9 units.

```python
items = [4, 7, 3, 6]
items.reverse()
print(items[1])
```

If the shipment contains at least 25 units, return `HOLD-<total>`. Otherwise, return `SEND-<total>`.

| Skill | Ask each question separately | Correct answer |
| --- | --- | --- |
| Code | What does the program print? | `3` |
| Math | How many units are in 3 boxes of 9? | `27` |
| Instructions | Which label applies to 27 units? | `HOLD-27` |

Now give the model only the program, the units per box, and the rule.
Can it still return `HOLD-27` when it has to calculate both intermediate answers itself?

We ask seven questions about each shipment in separate conversations.
We test each skill alone, each pair, and all three together.

## Why three teachers?

The idea is to train one specialist per skill with group relative policy optimization (GRPO).
One student then writes its own answers and learns from the specialist for each question.
This is multi-teacher on-policy distillation (MOPD). The student answers alone at test time.

The [DN-MOPD release](https://huggingface.co/collections/XINLI1997/dn-mopd) provides three teachers and two students, standard MOPD and DN-MOPD.
We also test the original Qwen3.5-2B model to see what it already knows.
We cannot rule out similar tasks in pretraining.

## What we want to learn

### Does specialist distillation make language models better learners of skill composition?

> Given the same compositional training data and compute budget, does the distilled student learn to solve unfamiliar combinations more efficiently than its original base model?

The student might score higher because it starts ahead. We measure how much each model improves from its own starting score.
We also track how many examples each model needs to reach the same accuracy.

We then ask whether two teaching methods improve that efficiency.

- Verified intermediate supervision gives the model a checked calculation (`3 × 9 = 27`) alongside the final answer (`HOLD-27`).
- Failure-driven training uses recurring mistakes to choose the next examples. If the model confuses boxes with units, it practices converting box counts into totals.

| Stage | What we compare |
| --- | --- |
| 1. Measure | Test the base model, three teachers, and two students on the same cases before extra training. |
| 2. Compare | Give the base model and the standard MOPD student identical practice. Test both with and without verified intermediate results. |
| 3. Choose practice | Compare random, varied, and failure-driven practice for both models at the same cost. |

We test combinations we leave out of training and check whether each model keeps its individual skills.
We measure the extra cost of training existing models. A comparison from scratch would also include teacher training and distillation.

Only Stage 1 is active. We have no live model results yet.
The [research plan](https://github.com/adhithyasash1/tiny-mopd/issues/7) lists the six Stage 1 tasks and the decisions that follow.

<details>
<summary>How to read the Stage 1 results</summary>

Compare the standard MOPD student's three-step accuracy with the base model's accuracy on the same cases.
Report the difference in percentage points, cases gained or lost, and ties.
Check how often each model solves the full task when it gets all three parts right separately.

The [scorer](tinymopd/score.py) estimates a 95% confidence interval from 10,000 paired bootstrap samples.
It keeps related cases together. If the interval includes zero, the direction of the difference remains uncertain.
The interval measures variation across cases. It cannot estimate variation across training runs.

</details>

<details>
<summary>Run the offline example</summary>

Use Python 3.12 or 3.13. Run these commands from the repository root in a virtual environment.

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -v
python3 -m tinymopd smoke
```

The smoke test records and replays 336 simulated answers. It needs no credentials, model downloads, or GPU.

To check Modal access separately, store `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` in a private `.env` file with permissions `600`.
Run `python3 -m tinymopd check`. This checks authentication without starting an app or checking credits.

Only `paid` starts a Modal app. Review the [budget and approval steps](https://github.com/adhithyasash1/tiny-mopd/issues/7) before any paid run.

</details>
