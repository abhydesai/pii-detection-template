# Fits on a rented GPU at RunPod

These scripts fit a use case's predictor on a GPU rented at
[RunPod](https://www.runpod.io), once per seed, and score each fit. The published scores
of this repo's use cases are produced with them. They are kept so that an update of the
template can run them again.

They are not part of the pipeline, and nothing under `token_classification/` uses them.
To train your own predictor, run the Fit command on any machine with a GPU.

## Running it

From the repo's root, after a trial of the fit has passed:

```
uv run --env-file .env python -m reference.runpod.remote_fit \
    --use-case use_cases/conll2003 --seeds 1,2,3,4,5 --card "NVIDIA L4" --hours 3
```

This rents a GPU and costs money. `--card` is the id in RunPod's list of GPU types, and
`--hours` is the time after which the pod, the rented computer, ends itself.
`RUNPOD_API_KEY` must be in the environment, which `--env-file .env` takes from `.env`.

## What it does

1. Checks that the trial has passed for this use case with these settings at this git
   commit, that the repo has no change that is not committed, and that the test records
   can be scored. The prepare run is the one the trial used. The commit is packed
   here, so a later one on this machine does not count.
2. Creates one pod at RunPod with the card and the time limit given.
3. Copies to it the commit, with its `uv.lock`, and the prepare run, installs what the
   fit needs, and checks that `torch` can use the GPU.
4. Runs the fit there once per seed, then Predict and Evaluate on the test records. Each
   of these and the install runs in the background on the pod, with its output in a file
   there, and your machine looks at it every 30 seconds with a short connection. What
   the fit prints is not shown as it runs; a command that fails shows the end of it.
5. Copies each run folder back as soon as it is made, and checks the copy against its hash
   on the pod. A copy that fails is made again, and the third failure stops the run.
6. Ends the pod.

## Rules

Each has a test against a made-up provider:

- **The pod ends itself.** Its start command sets a time limit, and when the limit passes
  the pod removes itself, whether or not your machine is still connected.
- **The script ends the pod on every way out,** a failure, an interrupt and a closed
  terminal included. A pod whose creation failed is found by its name and ended. When a
  pod cannot be ended, the error names it, to be ended by hand.
- **Ending a pod that is already gone is not an error.**
- **A broken connection does not stop the run or end the pod.** The commands go on on the
  pod, and your machine connects again every 30 seconds until the pod's time limit. A
  command is started once, even when the connection breaks as it starts. A command that
  fails on the pod ends the run and the pod, and its error shows the end of its log.
- **Nothing is deleted on the pod before its copy is checked.**
- The key for RunPod is read from the environment. It is never written to a file, a log
  or a run folder.

The provider is behind a small interface, `create`, `run`, `copy_to`, `copy_from` and
`end`, in `provider.py`. `runpod.py` is the built one. The tests use a local one that runs
the commands in a folder on the same machine.

At RunPod, the pod runs the public image of `uv` on Debian and is reached with `ssh` and
`scp`, which your machine must have. The ssh key is made for the one run. The pod's only
command waits for the hours to pass, and RunPod deletes the pod when that command ends.
When your machine sleeps or loses its connection, the command running on the pod goes on,
and the script carries on from it once it connects again. The next command starts only
then. When the pod's time limit passes first, the seeds copied back before are kept.

## What it writes

The run folder is under `runs/remote-fit/` in the use case folder. Its `run.json` has the
card and the hours. It holds `seed-<seed>/` for each seed, with its `fit/`, `predict/` and
`evaluate/`. Predict and the export take `seed-<seed>/fit/` as their `--fit-run`.

`seeds.csv` is one table: each number of the seeds' `metrics.json`, and its mean and
standard deviation over the seeds. The use case's target is compared with the mean. The
table is written again after each seed, so a run that fails has the seeds before it.
