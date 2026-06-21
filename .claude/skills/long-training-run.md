---
name: long-training-run
description: Use this skill when running long deep-learning training, fine-tuning, cross-validation, grid search, or any experiment expected to run for more than a few minutes. Governs background execution, real-time logging, checkpointing, resume, run directory organization, and health monitoring.
---

# Long Training Run Skill

Use this skill for any training or inference task expected to run for more than a few minutes, including: deep learning training, Transformer fine-tuning, K-fold cross-validation, hyperparameter search, large-batch inference, and any experiment where blocking the foreground is undesirable.

## Core Rules

1. Do NOT run long training as a blocking foreground command unless the user explicitly asks for it.

2. Prefer `tmux`, `screen`, `nohup`, or a background process. Always redirect stdout and stderr to log files.

3. Start the job, monitor the first 1–3 epochs or first few log updates to verify that loss, metrics, and checkpoints are being written, then report how the user can inspect progress later. Do not keep the foreground blocked watching a stable run.

4. Every long run MUST write logs to disk. Logs should include at minimum: epoch/step, train loss, validation loss, the primary metric(s), learning rate, and any errors or warnings.

5. Training logs must update in near real time. A long training job must not remain silent until an epoch finishes, unless the user explicitly accepts epoch-level logging.

6. Every long run MUST create an independent run directory. The directory name should include the stage/experiment identifier, key configuration parameters, and a timestamp.

```
outputs/<experiment_name>/runs/<YYYYMMDD_HHMMSS>_<key_config>/
```

7. Do NOT overwrite existing successful runs unless the user explicitly asks.

8. Save checkpoints during training, not only at the end. At minimum save:
   - `latest.pt` (or equivalent) — most recent state
   - `best.pt` (or equivalent) — best primary metric so far
   - `training_history.csv` — incremental metrics per epoch/step
   - `run_config.yaml` — reproducible configuration
   - `run_info.txt` — human-readable summary

9. Checkpoints should include: model state, optimizer state, scheduler state, scaler state (if using mixed precision), epoch, best metric, random seed, and any state needed to resume training from the exact point of interruption.

10. Every long training script MUST support resume through `--resume` or automatic detection of the latest checkpoint. A run that cannot be resumed is a bug.

11. Metrics must be saved incrementally to CSV or JSONL after every epoch. The experiment must remain analyzable even if interrupted mid-run.

12. For K-fold experiments, create one independent directory per fold. Never let different folds share or overwrite checkpoints or logs.

13. For text data with document-level semantics: split documents before chunking. Chunking first and then splitting can leak chunks from the same document across train and validation.

14. For K-fold experiments, save out-of-fold predictions with at minimum: sample index, true label, predicted label, probability/score, fold id, and config name.

15. If OOM, NaN, exploding loss, missing checkpoints, frozen metrics, or silent no-output behavior occurs: stop the run, diagnose the cause, reduce configuration if needed, and write the reason to the report. Do not let a failing run continue silently.

16. Plotting and report generation MUST read from saved metrics files. They must not depend on a still-running training process.

## Environment & Real-Time Logging

`conda run` and some shell pipelines can buffer stdout/stderr, causing logs to appear only after an epoch or after the whole process exits. This is not acceptable.

### Preferred Pattern (tmux + conda activate)

```bash
tmux new -s <session_name>
source <path_to_conda>/etc/profile.d/conda.sh
conda activate <env_name>
export PYTHONUNBUFFERED=1
python -u scripts/train.py --config configs/run.yaml 2>&1 | tee outputs/<run_dir>/train.log
```

Detach: `Ctrl-b d`  |  Reattach: `tmux attach -t <session_name>`

### Alternative: nohup + conda activate

```bash
nohup bash -lc 'source <path_to_conda>/etc/profile.d/conda.sh && conda activate <env_name> && export PYTHONUNBUFFERED=1 && python -u scripts/train.py --config configs/run.yaml' > outputs/<run_dir>/train.log 2>&1 &
echo $! > outputs/<run_dir>/pid.txt
```

### Alternative: nohup + conda run (use only if activation is inconvenient)

```bash
nohup conda run --no-capture-output -n <env_name> python -u scripts/train.py --config configs/run.yaml > outputs/<run_dir>/train.log 2>&1 &
echo $! > outputs/<run_dir>/pid.txt
```

### Real-Time Logging Checklist

1. Always use unbuffered Python: `python -u` or `export PYTHONUNBUFFERED=1`.
2. Training scripts must use `print(message, flush=True)` for progress output, or use a logger configured with immediate flush.
3. If piping through `tee`, add line-buffering when available: `stdbuf -oL -eL python -u ... 2>&1 | tee -a ...`
4. Before leaving a job unattended, run `tail -f outputs/<run_dir>/train.log` and confirm logs update in real time.
5. If logs do not update: check whether `conda run` is buffering, whether `-u` is set, whether the script only prints at epoch boundaries, and whether the process is alive and using compute resources.
6. If real-time logging cannot be achieved, stop and restart with the preferred pattern above. Do not continue a long opaque run.

## Required Files Per Run

Each run directory should contain:

```
run_config.yaml          — reproducible config (all hyperparameters, data paths, seeds)
run_info.txt             — human-readable summary (purpose, config summary, start time)
train.log                — full stdout/stderr
training_history.csv     — incremental metrics per epoch/step
best.pt / best_model.*   — checkpoint at best primary metric
latest.pt                — most recent checkpoint (for resume)
final_metrics.json       — final evaluation metrics
```

For validation or cross-validation runs, additionally:

```
val_predictions.csv      — per-sample predictions with scores
confusion_matrix.png     — or other evaluation plots
metrics_summary.csv      — aggregated metrics across folds/runs
```

## Health Check

After starting a long run, verify:

1. Process is alive (`ps aux | grep <script>` or `tmux ls`).
2. Compute resource is being used (GPU: `nvidia-smi`; CPU: `htop`).
3. Log file exists and is growing.
4. Logs update in near real time (use `tail -f`).
5. First train loss is finite (not NaN, not Inf).
6. Validation runs after the first epoch or configured interval.
7. `training_history.csv` is created and updated incrementally.
8. `latest.pt` and `best.pt` are created and updated.
9. No NaN, OOM, import error, missing key, or silent failure in logs.

Report back with:

```
Run started successfully.
Session/process:  <tmux session name or PID>
Log path:         outputs/<run_dir>/train.log
Run directory:    outputs/<run_dir>/
First loss/metric:<value>
Checkpoint:       <status>
Log streaming:    <real-time confirmed or issue noted>
Monitor:          tail -f outputs/<run_dir>/train.log
Resume:           <how to resume if interrupted>
```

## Completion Summary

When the run finishes (or you are asked to check status), summarize:

1. Whether the run completed successfully or was interrupted.
2. Best epoch and best validation metric.
3. Final metric(s).
4. Checkpoint paths.
5. Log path.
6. Whether resume is available.
7. Whether real-time logging worked.
8. Whether the result is ready for the next stage.
