# ARC-AGI-2 public score

Local run of Stylus's grid DSL on the public ARC-AGI-2 JSON files at commit `f3283f727488ad98fe575ea6a5ac981e4a188e49` (Apache-2.0). The ranker was updated only while solving the training demonstrations, then frozen for the evaluation set. Test outputs were used only to count matches.

Host: the development VM, not an Intel Celeron N4020. The search is a few hundred short programs per task, so it finished quickly here (0.80 s for all 120 evaluation tasks). That time is not an N4020 measurement.

| Split | Correct test outputs | Fully correct tasks |
| --- | --- | --- |
| Training (1000 tasks, 1076 test outputs) | 16 (1.5%) | 16 (1.6%) |
| Public evaluation (120 tasks, 167 test outputs) | 0 (0.0%) | 0 (0.0%) |

Rule: two attempts per test output, exact grid match, no partial credit, mean over test outputs. This is not a Kaggle leaderboard score. The private evaluation set was not downloaded and was not scored.
