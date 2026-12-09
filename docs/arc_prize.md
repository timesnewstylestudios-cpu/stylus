# Entering ARC Prize with Stylus

This is a map of the rules as published by ARC Prize, and a local file you can turn into a Kaggle notebook. Stylus does not create a Kaggle account, does not join the competition, and does not submit anything.

The dates below are from [ARC Prize 2026](https://arcprize.org/competitions/2026/archive), read on 9 December 2026.

## The 2026 contest is closed

- 25 March 2026: competition opened.
- 2 November 2026: submissions due.
- 8 November 2026: papers due.
- 4 December 2026: results announced.

There is nothing to submit to the 2026 contest after that deadline. The ARC-AGI-2 bonus (first eligible solution at 85% on the private set) was described as rolling forward to 2027 if nobody reached it. A future contest may reuse these rules. Read the live page before you rely on a date.

## Two tracks

| Track | What you solve | How a run is scored | What the notebook must produce |
| --- | --- | --- | --- |
| [ARC-AGI-2](https://arcprize.org/competitions/2026/arc-agi-2) | Static JSON grids | Exactly two guesses per test input. Either exact match scores 1, otherwise 0. The score is the mean over test outputs. | `submission.json` in the shape written by `notebooks/build_submission.py` |
| [ARC-AGI-3](https://arcprize.org/competitions/2026/arc-agi-3) | Interactive games, no written instructions | Relative Human Action Efficiency: completed levels, weighted toward later levels, compared with a human action count, capped at 1.15 per level | The official starter writes `submission.parquet`. Stylus does not generate that file. |

ARC-AGI-3's toolkit is the MIT-licensed PyPI package `arc-agi`. Its competition mode talks to the ARC API. Stylus does not open that API. `notebooks/arc_agi3_agent.py` refuses to invent random moves, because unfinished levels score nothing and extra actions make the efficiency score worse.

Kaggle evaluation has no internet. A notebook that calls a hosted model fails the rules and also fails technically.

## Does CC0 qualify?

Yes, for the rule ARC Prize published. The [2026 overview](https://arcprize.org/competitions/2026/archive) says code the submitter wrote must be under a permissive public-domain license, and it gives **CC0** and MIT-0 as the examples. Stylus is CC0 1.0 Universal.

Third-party code must allow public sharing. The examples they give are Apache-2.0 and GPLv3. The pieces this path uses:

| Piece | License | Role |
| --- | --- | --- |
| Stylus | CC0 | Solver and notebook glue |
| ARC-AGI-2 JSON | Apache-2.0 | Public tasks, downloaded, not committed |
| `arc-agi` on PyPI | MIT | ARC-AGI-3 games only, optional extra |
| NumPy, PyTorch | BSD-style | The small network, not the grid search |

You still have to publish the solution yourself. Eligibility also requires an open-source writeup attached to the Kaggle solution within seven days of the deadline, and prizes are at ARC Prize's discretion. CC0 removes Stylus as a reason to be rejected. It does not by itself win a prize.

## What score to expect

The solver is a few hundred short grid programs, not a fluent model. The network in Stylus is 326,865 parameters and is not the thing that emits grids. On the public ARC-AGI-2 evaluation set (120 tasks, commit `f3283f727488ad98fe575ea6a5ac981e4a188e49`) the measured score is **0/167 test outputs, 0.0%**. Training tasks were 16/1076 (1.5%). See `docs/measurements/arc_agi2_public.md`.

The ARC-AGI-2 bonus bar is 85% on the private set. This solver is not close. A ~1M-parameter network trained from random weights on chat text would not close that gap either. The private set was not downloaded and was not scored. ARC-AGI-3 would also be near zero for an agent that does not finish levels.

The public-eval run took 0.80 s on the development VM because the program set is small. That is not an N4020 measurement. It is far under a multi-hour Kaggle notebook limit, so the limit is not what holds the score down. The search is.

Hardware and the exact hour cap live on the Kaggle rules page for each track. The ARC-AGI-3 public descriptions say a notebook of up to about 9 hours, including an RTX 6000 option, with internet off. Confirm the number on Kaggle when you join. This notebook requests CPU and no internet.

## How you enter, when a contest is open

Do these yourself. The steps are the ones ARC Prize and Kaggle publish.

1. Create a Kaggle account. Stylus will not.
2. Open the track page (ARC-AGI-2 or ARC-AGI-3) and accept the competition rules. Joining is what spends your right to submit.
3. Download the public JSON once, on a machine that has a network: `python scripts/download_arc.py`. After that, solving is offline. The files are Apache-2.0 and stay out of git.
4. Build a local file so you can see the shape before you upload anything:

   ```bash
   python notebooks/build_submission.py --tasks models/arc/evaluation --output submission.json
   ```

5. On Kaggle, create a dataset and upload the Stylus source tree (`src/stylus`, `pyproject.toml`). Create a second dataset with the task JSON if the competition does not already attach it. Do not upload an API key.
6. Upload `notebooks/stylus_arc_agi2.ipynb` as a new notebook. In the notebook settings, turn internet **off** and leave the accelerator on CPU (or whatever the track allows). Attach the datasets.
7. The notebook looks for a directory named `stylus` that contains `arc/`, and for a directory of `*.json` tasks. It writes `/kaggle/working/submission.json`. It does not download.
8. Run the notebook (Kaggle calls the first successful run Phase A, Save & Run All). When it finishes, submit that output to the competition. That click is the submission. For ARC-AGI-3, the official starter's output file is `submission.parquet`, chosen in the Output File dropdown after `make submit`. Stylus does not run `make submit`.
9. Within the writeup window, attach a public solution writeup and keep the code under CC0 (or MIT-0). Third-party licenses must stay shareable.

Daily submission caps are on the Kaggle page. The ARC-AGI-3 starter documents 5 official submissions per day for that kit. Check the page you joined.

## Files

| File | Role |
| --- | --- |
| `notebooks/build_submission.py` | Local writer. No upload. |
| `notebooks/stylus_arc_agi2.ipynb` | CPU notebook, internet off, writes `submission.json`. |
| `notebooks/arc_agi3_agent.py` | Explains the interactive track and does not spam actions. |
| `docs/measurements/arc_agi2_public.md` | The 0.0% public-eval measurement. |
