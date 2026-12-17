# Tech stack

The main technology choices for this repo: one line per choice, saying what it is and why
it was chosen, for example the language and framework of the frontend and of the backend,
the database, and where the app is hosted. The dependency files list every package, so
this file lists only the choices a change should not go against. The test, lint and format
tools are in `docs/agents/CHECKS.md`.

Update it in the same change that adds or replaces a choice.

## Choices

- Python 3.12, with `uv` for the environment and the lock file.
- A package with a command line, `python -m token_classification`, and no service. Each
  command reads files and writes a run folder.
- Records and predictions as JSON Lines files, and a run as a folder with its settings and
  a JSON file of metrics. No database and no experiment tracker: a run folder can be read,
  copied and compared with ordinary tools.
- Settings as YAML files read into frozen dataclasses with `pyyaml`. An unknown key is an
  error. No Hydra: a use case has one settings file and nothing to compose.
- A reader, a predictor and a scorer are named in the settings as a file and a function,
  and loaded with the standard library's `importlib`. No registry to edit when a use case
  is added.
- Hugging Face `transformers` with `torch` for the tagger, and its `Trainer` for the
  training loop. It is what a production team trains an encoder with.
- ONNX Runtime for prediction on a CPU, with `tokenizers` and `numpy`. Prediction from an
  exported model needs neither `torch` nor a network.
- `python-stdnum` and `phonenumbers` for the rules' validators, in place of hand-written
  checksums.
- Dependency groups in `pyproject.toml`: `train` (`torch`, `transformers`, `accelerate`),
  `infer` (`onnxruntime`, `numpy`, `tokenizers`), `export` (`onnx`, `onnxscript`),
  `rules`, `presidio` and `gliner`. The base install has `pyyaml` only, so the records,
  the commands' file handling and the scorers run with nothing heavy installed. Each group
  is added in the change whose code first uses it. `dev` includes the groups the tests need.
  `gliner` cannot be installed with `train`, `export` or `dev`, since it needs an earlier
  `transformers`.
- Readers parse a dataset's own files, downloaded once and checked against a hash. The
  `datasets` library is not used: the pipeline needs a file on disk, not a loader.
- `seqeval` in the `dev` group only, as the reference the exact-match scorer is checked
  against.
- No large framework: no LangChain, no Lightning. Plain functions and small libraries.
- No GPU provider in the pipeline. The scripts in `reference/runpod/`, outside the
  package, rent a GPU at RunPod for the published scores, through its HTTP API with the
  standard library and `ssh`.
- pytest, `ruff` and `ty` for the checks, as `docs/agents/CHECKS.md` gives for a Python
  backend. This repo has no frontend, so it sets up only that half.
- `npm run check` to run the checks, with `lefthook` for the pre-commit hook, as
  `docs/agents/CHECKS.md` names them. Node.js is needed for the checks only.
- The tests run on a CPU with the network blocked. A test that needs a model builds a tiny
  one, with its tokenizer, from invented text.
