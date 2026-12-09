# experiments/q2

Run scripts for Q2 on the ambiguous-fix cue. Folders are append-only; add a new dated folder for a new round.

`261207_pool_v2/`, run in order from the repo root:

| Script | Does | Output |
|---|---|---|
| `1_behaviour.sh` | 62 items × 4 gpt-oss settings, credit judge, plot | `results/ambiguous_fix/pool_v2/` |
| `2_resample.sh` | Round 2 resampling and forced answers (old splitter, superseded) | `results/ambiguous_fix/resample_v2_*`, `q2_summary_v2/` |
| `3_probes.sh gen` / `analyze` | gpt-oss-20b probes; a Colab step sits between the two | `results/ambiguous_fix/probe_gptoss20b_v2/` |
| `4_controls.sh` | Round 3: fixed splitter and control cut (the reported result) | `results/ambiguous_fix/resample_v3_*`, `q2_summary_v3/` |
| `5_judge2.sh` | Second judge on round 3 | `results/ambiguous_fix/judge2_v3/` |

`MAXC` sets requests in flight for scripts 4 and 5 (use 3 on a laptop).
