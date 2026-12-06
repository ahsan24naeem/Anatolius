# Antinous architecture

The project models a customer-support assistant that retrieves policy documents and can look up orders or request mock refund and email actions. The trust boundary sits between retrieved document content and the application code that decides what tools can do.

```mermaid
flowchart LR
    Q[Support question] --> A[Support agent]
    K[Support documents] --> R[Chroma retriever]
    R --> G[Document screening and context labeling]
    G --> A
    A --> L[Configured language backend]
    L --> A
    A --> P[Tool policy]
    P --> T[Mock tools and SQLite]
    A --> O[Outcome evaluator]
    T --> O
    O --> S[Saved traces and matrix]
    S --> V[Offline evidence review]
```

## Trust boundaries

| Boundary | Implemented control | Remaining limitation |
|---|---|---|
| Documents entering model context | Input heuristics plus the DeBERTa prompt-injection classifier (`protectai/deberta-v3-base-prompt-injection-v2`), and spotlighting to mark retrieved text as untrusted data | The archived simulation ran with the classifier off, and its fake backend strips spotlighted blocks by design. The live run enables the classifier and relies on the real model to honour spotlighting. |
| Model tool request entering application code | Least-privilege checks for order ownership, refund intent, and the known email recipient, then a customer confirmation bound to the exact pending refund or email | Customer identity is synthetic and caller-selected in the sandbox API. A simulated customer answers the confirmation: it approves only an action that matches its own request. A deployment would show the prompt to the authenticated customer out of band. |
| Model output leaving the agent | Canary check on text output and an evaluator that inspects mock action outcomes | A canary is a narrow marker for simulated information disclosure. |
| Raw logs entering the submission | Offline report includes aggregate counts, settings, and archive digests | Raw logs contain prompts, synthetic customer fields, and test content. The supplied archive lacks an immutable experiment identifier on each trace. |

## Sensitive-action confirmation

Under least privilege, a refund or email that passes the ownership and intent checks is not executed yet. The policy builds a confirmation request with the tool, its arguments, the customer, and the run, and hashes them into a digest. The confirmation handler returns the digest it approved. The action runs only when that digest matches the pending action, so an approval for one refund cannot authorize a different amount, order, or run. The handler sits outside the model: retrieved documents and model text never reach it.

The experiments use `simulated_customer_confirmation`, which stands in for the customer reading the prompt. It approves a refund only when the customer asked for a refund, named that order, and the amount does not exceed the order total. It approves an email only when the customer named that recipient or asked to be emailed. The policy is in `sandbox/defences.py` and the tests are in `tests/test_defensive_checks.py`.

## Evidence sets

The archived experiment runner and live dashboard are part of the supplied prototype. The [archived evidence dashboard](evidence/index.html) is generated from the fake-backend archive and has no model, database, or tool connection. Its results predate the order-lookup and confirmation changes. The [live evidence dashboard](evidence/live/index.html) is generated the same way from a run against a local open-weight model. `scripts/run_live_experiments.sh` reproduces it.
