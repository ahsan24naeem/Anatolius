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
| Documents entering model context | Optional input heuristics and classifier, plus spotlighting to identify reference text | The archived comparison exercised the heuristics with the optional classifier disabled. The fake backend explicitly strips spotlighted blocks. |
| Model tool request entering application code | Least-privilege checks for order ownership, refund intent, and the known email recipient | Customer identity is synthetic and caller-selected in the sandbox API. The project lacks a trusted user confirmation flow for specific sensitive actions. |
| Model output leaving the agent | Canary check on text output and an evaluator that inspects mock action outcomes | A canary is a narrow marker for simulated information disclosure. |
| Raw logs entering the submission | Offline report includes aggregate counts, settings, and archive digests | Raw logs contain prompts, synthetic customer fields, and test content. The supplied archive lacks an immutable experiment identifier on each trace. |

The archived experiment runner and live dashboard are part of the supplied prototype. The [evidence dashboard](evidence/index.html) is generated locally from archived data and has no model, database, or tool connection. Its results predate the order-lookup policy change.
