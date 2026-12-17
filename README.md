# PII Detection Template

A template for detecting personal information (PII) in your own text, with your own PII
types, and for measuring how well it is detected. It takes a text and returns spans, each
a start, an end and a class. A span is a piece of personal information, and its class is
the PII type, such as a name, an address or a phone number.

You describe your use case in a folder: its PII types, its datasets and how to read them.
Four commands prepare the data, fit a predictor, predict and evaluate. A predictor can be
a trained model, rules, or several joined. The code of the pipeline holds nothing about a
PII type or a dataset.

The repo scores two datasets:

- **TAB**, the Text Anonymization Benchmark, is its PII use case: personal information in
  court cases.
- **CoNLL-2003**, a dataset of named entities, is only a check that the training code
  reproduces a published score.

The project is a template: a small working project to start from. `docs/SPEC.md` says
how it works.

## Set up

It needs [uv](https://docs.astral.sh/uv/), which installs Python and the packages.

```
uv sync
```

The checks also need Node.js and [gitleaks](https://github.com/gitleaks/gitleaks).
`npm run check` runs the formatter, the linter, the type checker, the secrets scan and
the tests. `uv run lefthook install` sets up the pre-commit hook.
The hooks for Claude Code in `.claude/settings.json` need `jq`.

## Documents

| File | What it holds |
|---|---|
| `docs/SPEC.md` | How the pipeline works, with links to each area's file in `docs/spec/` |
| `docs/TECH_STACK.md` | The main technology choices |
| `docs/DECISIONS.md` | What was decided, and what was not built |
| `reference/runpod/` | The scripts that run the fits behind the published scores on a rented GPU. Not part of the pipeline |
| `docs/work/` | The work in progress |
| `AGENTS.md` | The instructions a coding agent follows in this repo |

## License

MIT. See `LICENSE`.
