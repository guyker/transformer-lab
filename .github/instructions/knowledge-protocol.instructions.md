---
applyTo: "**"
---

# Knowledge protocol

The repository keeps durable knowledge in `docs/knowledge/`: one Markdown file per entry, indexed in
`docs/knowledge/index.md`. Tooling: `kb.ps1` from the project-memory skill
(`~/.copilot/skills/project-memory/scripts/kb.ps1`).

## Read before

Substantive behaviour/contract, schema, threading, lifetime or composition changes; removing apparent redundancy;
or important defect claims. Search the feature/concept; use `related -Path <file>` for key paths only as needed.
Usually read 1-3 relevant entries and the owning design section, not the whole index/base. Surface relevant material
conflicts. Empty results alone do not require more searches or a user question.

## Record selectively

Write only verified, non-obvious lessons likely to prevent important future mistakes, not already adequately
captured by code, design, instructions or existing knowledge.

| Trigger | Kind |
|---|---|
| A user-visible workflow, behavior, or contract that should remain stable | `decision` or `domain` |
| Product, clinical or deployment context needed to understand behavior | `domain` |
| A technical constraint or trap with a demonstrated recurring risk to product behavior | `constraint` or `trap` |
| A choice between real alternatives a future reader could not re-derive | `decision` |
| An unresolved, verified defect materially affecting an important workflow | `defect` |
| A correction establishing a lasting important product requirement | `preference` |

The knowledge base is not a development diary. Do not record routine language/runtime/toolset migrations, dependency
updates, refactors, type/structure changes, or build churn unless they alter product behavior or expose a verified
recurring risk. Preferences spanning repositories belong in the global skill or user instructions, not each project.
One concise entry per coherent functional lesson, not per file, class or iteration.
If value is marginal, skip the entry; ask only when the underlying requirement affects the work.

Not for: routine progress, what the diff already shows, anything already in an instruction file or `DESIGN.md`, or speculation.

## How

1. `kb.ps1 new -Kind <kind> -Title "<one line>" -Area <area> -Cite "<path>#<Type.Member>"`; fill in **Fact** (evidence
   first) and **Why it matters**; a decision also lists what was rejected. Use the `areas` in `kb.config.json`.
2. Cite code by path and symbol, never by line number. Nothing to cite: `uncited: "<reason>"`. Write for a reader with
   no memory of this conversation. Never record secrets, credentials or patient data.
3. One coherent lesson per entry. Never edit an old entry's meaning: supersede it (`kb.ps1 status -Id <old>
   -Status superseded -By <new>`) or mark it fixed (`-Status fixed`; `-By` only for a separate important lesson).
4. Run `kb.ps1 check -Id <id>`, then tell the user the id and title.

## After changing code

Review only claims plausibly invalidated by significant changes. `affected` (`-Staged` when relevant) is an optional
shortlist, not a required task/commit step. Unchanged facts need no date-only writes or ID lists.
Repair moved citations; supersede confirmed changed claims. Mark recorded defects fixed without a separate fix
entry unless a distinct important lesson emerges. Skip maintenance for routine and staging/commit-only tasks.
Update owning design for meaningful behaviour/contracts/flow changes.

## When the knowledge is missing or wrong

- Empty results: use code/design. Consult history or ask a question only for a blocking requirement; apply the
  importance gate before recording any answer.
- An entry contradicts the code or `DESIGN.md`: say so; the code is current behaviour, `DESIGN.md` wins on intended
  behaviour; supersede the stale entry once confirmed.
- `kb.ps1` unavailable: read `docs/knowledge/index.md` and the entry files directly, and write entries by hand from
  `docs/knowledge/README.md`.
- Generated documentation (wikis, `llms.txt`, exports) is derived and never outranks `DESIGN.md` or an entry.
