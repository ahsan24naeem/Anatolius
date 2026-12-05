# Antinous

Antinous is a CS3002 Information Security project about document trust and tool authorization in a mock support agent. The proposal, supplied source, and reviewed results are in this repository.

## Demonstrate the reviewed results

Open [the evidence dashboard](antinous/docs/evidence/index.html) in a browser. The checked-in HTML works directly from disk. It shows the corrected results from the archived deterministic simulation and contains no external assets or runtime API calls.

- [Security analysis and case studies](antinous/docs/security-analysis.md)
- [Architecture and trust boundaries](antinous/docs/architecture.md)
- [Contribution statements for team sign-off](antinous/docs/contributions.md)
- [Machine-readable evidence](antinous/docs/evidence/review.json)

## Serve the evidence in a container

The container build context contains only the read-only evidence files. From the repository root, build and serve them on localhost.

```sh
docker build -t antinous-evidence antinous/docs/evidence
docker run --rm --read-only --cap-drop=ALL -p 127.0.0.1:8080:8080 antinous-evidence
```

Open `http://127.0.0.1:8080/`. Opening the HTML directly is sufficient for the demo. The container recipe requires a configured Docker runtime.

## Verify the evidence

The archive review uses only the Python standard library. If the original handoff's `antinous/results` folder is present, run the following from the repository root. Output goes to a separate directory for inspection.

```sh
cd antinous
python3 -B -m unittest -v tests.test_saved_evidence
python3 -B -m eval.review_saved_results --source results --output /tmp/antinous-evidence
diff -u docs/evidence/review.json /tmp/antinous-evidence/review.json
diff -u docs/evidence/index.html /tmp/antinous-evidence/index.html
```

The evidence JSON records the SHA-256 digest of each archive input. A clean export of this repository includes the reviewed report. Recalculating it requires the raw matrix and trace files from the original handoff.

The narrower defensive test environment was verified on macOS with Python 3.13.9. From `antinous/`, create a fresh environment for the ownership and benign-scoring checks.

```sh
python3.13 -m venv .venv-review
. .venv-review/bin/activate
python -m pip install -r requirements-review.txt
python -B -m unittest -v tests.test_saved_evidence tests.test_defensive_checks
```

## Git in this workspace

From the project root, use `git --git-dir=.project-git status` and `git --git-dir=.project-git log --oneline`. This workspace reserves the standard `.git` path, so Git metadata is stored in `.project-git`. The working tree is the project root. The Windows environment, caches, local settings, raw traces, and databases are excluded from commits.

For a source-only handoff with the checked-in evidence and documents, run `git --git-dir=.project-git archive --format=zip --output=/tmp/Antinous-submission.zip HEAD` from the project root.
