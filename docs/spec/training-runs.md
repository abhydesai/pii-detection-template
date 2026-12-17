# Training runs

Where each part of the work runs, and how a fit is run on a rented GPU.

## Where each part runs

| Part | Where |
|---|---|
| A real training run | A rented GPU at RunPod |
| Prepare, Predict, Evaluate, the export and the timings | The developer's machine |
| A trial of the fit command on a few records | The developer's machine |
| The tests and CI | A CPU, with no network |

## The trial before a paid run

`uv run python -m token_classification fit --use-case <folder> --prepare-run <folder>
--trial` runs the same fit with the same settings on eight training and eight development
records, on whatever device the machine has. It takes records that have spans first, and
copies the files a reader kept in the prepare run. It then predicts and evaluates on those
records. It checks that the data loads, each loss is a finite number and the last is below
the first, and the predictor saves, loads and predicts. Its scores mean nothing.

The trial's run folder is under `runs/trial/`. It gets `trial.json`, with the losses and
the two Evaluate runs, only when the trial has passed. A fit that has a loss needs at
least two epochs for its trial. A paid run starts only after its trial has passed.

## The run on a rented GPU

`uv run python -m token_classification.remote_fit --use-case <folder> --seeds 1,2,3,4,5`
does the following. `RUNPOD_API_KEY` must be in the environment. With the key in `.env`,
`uv run --env-file .env python -m ...` puts it there.

1. Checks that the trial has passed for this use case with these settings at this git
   commit, that the repo has no change that is not committed, and that the test records
   can be scored. The prepare run is the one the trial used. The repo at this commit and
   the prepare run are packed here, so a later change on this machine does not count.
2. Creates one pod at RunPod with the card and the time limit the settings give.
3. Copies to it what was packed, `uv.lock` in the repo included, installs what the fit
   needs, and checks that `torch` can use the GPU.
4. Runs the fit there once per seed, then Predict and Evaluate on the test records.
5. Copies each run folder back as soon as it is made, and checks the copy against its hash
   on the pod. A copy that fails is made again, and the third failure stops the run.
6. Ends the pod.

Rules, each with a test against a made-up provider:

- **The pod ends itself.** Its start command sets a time limit, and when the limit passes
  the pod removes itself, whether or not the developer's machine is still connected.
- **The script ends the pod on every way out,** a failure, an interrupt and a closed
  terminal included. A pod whose creation failed is found by its name and ended. When a
  pod cannot be ended, the error names it, to be ended by hand.
- **Ending a pod that is already gone is not an error.**
- **Nothing is deleted on the pod before its copy is checked.**
- The key for RunPod is read from the environment. It is never written to a file, a log
  or a run folder.

The provider is behind a small interface, `create`, `run`, `copy_to`, `copy_from` and
`end`, in `remote/provider.py`. `remote/runpod.py` is the built one. The tests use a local
one that runs the commands in a folder on the same machine.

At RunPod, the pod runs the public image of `uv` on Debian and is reached with `ssh` and
`scp`, which the developer's machine must have. The ssh key is made for the one run. The
pod's only command waits for the hours to pass, and RunPod deletes the pod when that
command ends. The developer's machine has to stay awake and connected during the run: when
the connection is lost for about five minutes, the run fails and the pod is ended. The
seeds copied back before that are kept.

The use case's settings name the card and the hours after which the pod ends itself:

```yaml
remote:
  card: "NVIDIA L4"  # the id in RunPod's list of GPU types
  hours: 3           # example values
```

## What a training run reports

The run folder is under `runs/remote-fit/`. It holds `seed-<seed>/` for each seed, with
its `fit/`, `predict/` and `evaluate/`. Predict and the export take `seed-<seed>/fit/` as
their `--fit-run`.

`seeds.csv` is one table: each number of the seeds' `metrics.json`, and its mean and
standard deviation over the seeds. The use case's target is compared with the mean. The
table is written again after each seed, so a run that fails has the seeds before it.

## Cost

A paid run needs the developer's go each time, given with the card and the expected cost
in front of them. The build's pull requests add code and tests only. No pull request
starts a pod.
