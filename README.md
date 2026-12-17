# Token Classification Template

A Python pipeline for token classification: it takes a text and returns spans, each a
start, an end and a class. Named entity recognition and PII detection are two uses of it.

The pipeline holds nothing about a domain or a dataset. A use case is a folder with its
classes, its datasets and how to read them, and four commands prepare the data, fit a
predictor, predict and evaluate. A predictor can be a trained model, rules, or several
joined.

The project is a template: a small working project to start from. It is not built yet.
`docs/SPEC.md` says how it works, and `docs/work/build-token-classification-pipeline.md`
is the plan it is built from.

## Documents

| File | What it holds |
|---|---|
| `docs/SPEC.md` | How the pipeline works, with links to each area's file in `docs/spec/` |
| `docs/TECH_STACK.md` | The main technology choices |
| `docs/DECISIONS.md` | What was decided, and what was not built |
| `docs/work/` | The work in progress |
| `AGENTS.md` | The instructions a coding agent follows in this repo |

## License

MIT. See `LICENSE`.
