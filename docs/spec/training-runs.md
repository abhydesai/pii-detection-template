# Training runs

Where each part of the work runs, and how a fit is tried before it is run in full.

## Where each part runs

| Part | Where |
|---|---|
| Fit | A machine with a GPU |
| Prepare, Predict, Evaluate, the export and the timings | Any machine |
| A trial of the fit command on a few records | Any machine |
| The tests and CI | A CPU, with no network |

The Fit command is the same on every machine and uses the GPU it finds. The pipeline
holds nothing about a company that rents out GPUs.

## The trial before a full run

`uv run python -m token_classification fit --use-case <folder> --prepare-run <folder>
--trial` runs the same fit with the same settings on eight training and eight development
records, on whatever device the machine has. It takes records that have spans first, and
copies the files a reader kept in the prepare run. It then predicts and evaluates on those
records. It checks that the data loads, each loss is a finite number and the last is below
the first, and the predictor saves, loads and predicts. Its scores mean nothing.

The trial's run folder is under `runs/trial/`. It gets `trial.json`, with the losses and
the two Evaluate runs, only when the trial has passed. A fit that has a loss needs at
least two epochs for its trial. Run it before each full run, so that a fault shows before
the long fit. The Fit command does not check that this was done. The scripts below do.

## The runs behind the published scores

The scores in the use cases' `README.md` files come from fits on a rented GPU, one per
seed. The scripts that run them are in `reference/runpod/`, outside the package, and its
[README](../../reference/runpod/README.md) describes them. They are kept so that an update
of the template can run them again. A fit there does not depend on the connection to the
pod: it runs in the background on the pod, and a broken connection is tried again until
the pod's time limit.

A paid run needs the developer's go each time, given with the card and the expected cost
in front of them. No pull request starts one.
