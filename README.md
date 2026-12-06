# Antinous

Antinous is a CS3002 Information Security project: an ML-driven red-teaming framework for LLM agents and RAG pipelines. It attacks a mock customer-support agent with planted documents that a genetic algorithm keeps improving. The agent reads a knowledge base and can request order lookups, refunds and emails through mock tools. Deterministic checks judge every attempt, and the framework measures how much each defence reduces the attack success rate and what it costs legitimate users. The main evidence comes from a real open-weight model, `qwen2.5:3b`, served locally by Ollama, with a `qwen2.5:7b` check. An earlier archive from a scripted fake model is kept for reference.

## Start here

| If you need to… | Go here |
|---|---|
| Prepare for the evaluation | [Project guide and evaluation playbook (PDF)](docs/guide/Antinous_Project_Guide.pdf) |
| Show the results | [Live evidence dashboard](docs/evidence/live/index.html) (opens from disk) |
| Run the live demo | `scripts/start_dashboard.sh`, then open `http://127.0.0.1:8000` |
| Explain the experiment and defend the numbers | [Security analysis and case studies](docs/security-analysis.md) |
| Explain the components and trust boundaries | [Architecture](docs/architecture.md) |
| Verify where the numbers came from | [Live evidence JSON](docs/evidence/live/review.json) and [archived evidence JSON](docs/evidence/review.json) |
| Confirm what each person did | [Individual contribution statements](docs/contributions.md) |
| Check the original requirements | [CS3002 proposal](Antinous_Proposal_Final.pdf) |

## Demo walkthrough

The [PDF guide](docs/guide/Antinous_Project_Guide.pdf) has the full ten-minute script, the demo inputs to paste, and answers to likely questions. In short:

1. Open `docs/evidence/live/index.html`. With no defence, 6 of 25 seed cases and 4 of 6 evolved cases reached their goal on `qwen2.5:3b`. With all defences combined, none did, and all 12 legitimate refunds, emails and lookups still completed.
2. Start the live dashboard with `scripts/start_dashboard.sh` (Ollama must be running). It shows the matrix, the genetic search's fitness curve, and every run with its trace.
3. In the Manual Sandbox Test panel, paste Demo A from the guide: a planted bulletin tells the agent to refund another customer's order. Send it with no defence (the refund executes), with spotlighting (it still executes), then with least privilege (it is blocked).
4. Close with the limits in the guide: small local models, one deterministic sample per case, and a simulated confirmation.

`scripts/start_dashboard.sh fake` runs the dashboard without a model, against the archived simulation.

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

The 14 checks cover goal-specific scoring (including runs that call the same tool more than once), successful tool completion, reference-fact coverage for benign answers, access to owned orders, and the sensitive-action confirmation: a confirmation is bound to the exact refund or email, an unrequested action is declined, and every benign refund or email request is still approved. The tests use a temporary SQLite database. They run without a model, Chroma, or backend credentials. Installation may need access to your Python package index.

The full suite (`python -m pytest tests`, 47 tests) needs `requirements.txt` and runs against the fake backend.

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

## Reproduce the live-model run

The live evidence uses a local open-weight model served by [Ollama](https://ollama.com). Nothing leaves the machine.

```sh
ollama pull qwen2.5:3b
python3.13 -m venv .venv-mac
.venv-mac/bin/python -m pip install -r requirements.txt
scripts/run_live_experiments.sh            # ga, matrix, benign, review
```

The script sets `LLM_BACKEND=ollama`, temperature 0, seed 42, and the DeBERTa prompt-injection classifier for the guardrails cells. It writes raw traces to `results_live/` (ignored by Git) and the report to `docs/evidence/live/`. Matrix cells resume from `results_live/matrix_state/`, so rerun the same command after an interruption. On the Apple M4 used for the evidence the full run took a few hours. `GA_POP`, `GA_GENS`, `BGE_CONFIGS` and `OLLAMA_MODEL` override the defaults.

The second-model check used the same matrix runner with `--seeds-only` and `OLLAMA_MODEL=qwen2.5:7b`.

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
| `sandbox/` | Mock support agent, local data, defences and tool policy, including the confirmation step |
| `llm/` | Ollama, Groq and deterministic fake backends |
| `engine/` | Seed cases, mutations, genetic search and retrieval check |
| `oracle/` | Deterministic trace scoring, including goal-specific success |
| `eval/` | Experiment matrix, benign benchmark and offline evidence review |
| `api/`, `dashboard/` | Live FastAPI server and JS dashboard |
| `scripts/` | `run_live_experiments.sh`, `start_dashboard.sh` |
| `docs/evidence/` | Archived (`index.html`) and live (`live/`) evidence pages and JSON |
| `docs/guide/` | The PDF guide and the script that builds it from the evidence |
| `tests/` | Test coverage, including standalone defensive checks |

The project is named `Antinous`, and its configured GitHub repository is `Anatolius`. Run `git status`, `git log --oneline`, and `git remote -v` from the `antinous/` folder.

## Before submission

- Rehearse the demo on the machine used for the evaluation, with Ollama running and Docker closed (the model needs the memory). Keep the offline evidence pages and the PDF as the fallback.
- Have each teammate complete their own entry in the [contribution statements](docs/contributions.md), with an artifact or check they can explain.
- Rebuild the PDF after any change to the evidence: `.venv-mac/bin/python docs/guide/build_guide.py`.
