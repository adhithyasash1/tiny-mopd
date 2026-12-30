# Tiny-MOPD

Can a model use three skills together when it learns them separately?

Separate scores for code, math, and instruction following can hide mistakes on tasks that require all three.
Tiny-MOPD measures how often that happens and asks which training examples are worth paying for.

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

Why not train on the full task? That could improve shipping labels without telling us whether the student can handle new combinations.
With three skills, we can teach pairs and reserve the full task for evaluation.

| Stage | Question | How we test it |
| --- | --- | --- |
| 1. Measure | Which cases does the student solve or miss compared with the base model? | Test all six models on the same seven questions per case. |
| 2. Test transfer | Does practice on pairs improve three-step answers? | Compare individual practice with paired practice. Keep all three-step examples out of both training sets. |
| 3. Test variety | How should you spend a fixed budget? | Compare repeating a few pairs with practicing a wider range of pairs at the same cost. |

The goal is to find the lowest-cost training approach that improves three-step accuracy while preserving individual skills.

Only Stage 1 is active. We have no live model results yet.
The [research plan](https://github.com/adhithyasash1/tiny-mopd/issues/7) lists the six Stage 1 tasks and the decisions that depend on their results.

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
