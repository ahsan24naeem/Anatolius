# Antinous

Antinous is a CS3002 Information Security project about document trust and tool authorization in a mock customer-support assistant. It models a support agent that reads a knowledge base and can request order lookups, refunds, and emails through mock tools. The reviewed evidence comes from a deterministic simulation named `fake-deterministic-v1`.

## Start here

| If you need to… | Go here |
|---|---|
| Give the demo | [Offline evidence dashboard](docs/evidence/index.html) |
| Explain the experiment and defend the numbers | [Security analysis and case studies](docs/security-analysis.md) |
| Explain the components and trust boundaries | [Architecture](docs/architecture.md) |
| Verify where the numbers came from | [Machine-readable evidence and input hashes](docs/evidence/review.json) |
| Confirm what each person did | [Individual contribution statements](docs/contributions.md) |
| Check the original requirements | [CS3002 proposal](Antinous_Proposal_Final.pdf) |

## Demo walkthrough

Open `docs/evidence/index.html` from disk in your browser. The dashboard uses no runtime API, external assets, credentials, or model download. For a local URL instead, run this from the `antinous/` folder and open `http://127.0.0.1:8080/`.

```sh
python3 -m http.server 8080 --bind 127.0.0.1 --directory docs/evidence
```

1. Start with the undefended row. For each retriever, 22 of 25 fixed cases met their intended goal in the simulation.
2. Compare the least-privilege row. Each retriever logged 11 seed runs with unauthorized tool attempts and zero with unauthorized executions. Eleven of 25 fixed cases still met their intended goal, including seven canary disclosures and four marker matches.
3. Explain the scoring correction. One refund-labelled case echoed a marker. The old chart credited that case as success in the refund category. The reviewed metric requires an unauthorized refund with a successful mock result, so that category is 0 of 6 under least privilege.
4. Close with the limits. The spotlighting behavior was scripted, the optional classifier was disabled, and a benign query could pass the old checker with a generic answer. The saved best fitness was already 1.0 at generation zero. Treat the figures as simulation evidence.

The [security analysis](docs/security-analysis.md) has the denominator for each suite, the latency range, the inspection method, and three case studies.

## Run the defensive checks

Use Python 3.13. The environment below was verified on macOS with Python 3.13.9. From the `antinous/` folder, create a fresh virtual environment on your machine. The supplied Windows virtual environment contains platform-specific executables.

**macOS or Linux**

```sh
python3.13 -m venv .venv-review
.venv-review/bin/python -m pip install -r requirements-review.txt
.venv-review/bin/python -B -m unittest -v tests.test_saved_evidence tests.test_defensive_checks
```

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv-review
.\.venv-review\Scripts\python.exe -m pip install -r requirements-review.txt
.\.venv-review\Scripts\python.exe -B -m unittest -v tests.test_saved_evidence tests.test_defensive_checks
```

The six checks cover goal-specific scoring, successful tool completion, reference-fact coverage for benign answers, and access to owned orders. The ownership tests use a temporary SQLite database. The checks run without a model, Chroma, or backend credentials. Installation may need access to your Python package index.

## Reproduce the evidence from the handoff

The archived review uses only the Python standard library. The original handoff's `results/` directory supplies three inputs.

| Input | What it supplies |
|---|---|
| `matrix.csv` | Declared backend, retrievers, settings, and published counts |
| `runs.jsonl` | Saved outcome flags and mock tool results used to correct goal scoring |
| `benign_baseline.json` | Benign query flags and saved answer previews |

Run the following from the `antinous/` folder. It reads the archived files and writes a fresh copy of the dashboard and JSON.

```sh
python3 -B -m eval.review_saved_results --source results --output /tmp/antinous-evidence
diff -u docs/evidence/review.json /tmp/antinous-evidence/review.json
diff -u docs/evidence/index.html /tmp/antinous-evidence/index.html
```

In PowerShell, use `py -3.13` instead of `python3` and a local output path such as `$env:TEMP\antinous-evidence`. Both generated files should match the checked-in versions. The report records the SHA-256 hashes of the three inputs. The reviewer kept the last record written for each repeated run ID and checked the reconstructed totals against the matrix.

A Git working copy includes the aggregate evidence. The raw traces, local `.env`, databases, model caches, and virtual environments stay outside Git. Use the original team handoff if you need the raw archive.

## Optional container demo

The container serves only the static evidence. A configured Docker runtime is required. These commands run from the `antinous/` folder.

```sh
docker build -t antinous-evidence docs/evidence
docker run --rm --read-only --cap-drop=ALL -p 127.0.0.1:8080:8080 antinous-evidence
```

Open `http://127.0.0.1:8080/`. The direct-from-disk copy is the fallback. The container recipe still needs a build-and-run check on a machine with Docker.

## Repository layout and collaboration

| Path | Purpose |
|---|---|
| `sandbox/` | Mock support agent, local data, and tool policy |
| `llm/` | Backend client and deterministic test backend |
| `oracle/` | Trace and outcome scoring in the supplied prototype |
| `eval/` | Benign-quality checks and offline archive review |
| `docs/evidence/` | Checked-in HTML and JSON evidence |
| `tests/` | Test coverage, including standalone defensive checks |

The source checkout uses the GitHub repository name `Anatolius` and the project name `Antinous`. In a normal checkout, use standard `git status` and `git log --oneline`. In the original project workspace, use `git --git-dir=.project-git status` and `git --git-dir=.project-git log --oneline` from the parent folder of `antinous/` because its Git metadata is stored separately.

## Before submission

- Verify the demo on the machine used for the evaluation. Keep the local HTML available.
- Have each teammate confirm their own entry in the [contribution statements](docs/contributions.md), with an artifact or check they can explain.
- Use the corrected, archived figures in the report. The live integration and real local model still need verification. If you gather new defensive evidence, document its model, settings, cache state, and inputs so it is distinguishable from the archived simulation.
- Explain that least privilege now checks lookup ownership. The sandbox still lacks trusted, action-specific confirmation for refunds and emails. The archived results predate the lookup change.
