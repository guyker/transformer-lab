# Knowledge base

Durable "why" knowledge for this repository: decisions, traps, constraints, preferences, domain facts and known
defects. One Markdown file per entry; `index.md` lists them (generated, do not edit). Design ("what the system is")
lives in `DESIGN.md` files; rules live in `.github/instructions/`; issue and change history lives in work items and
commits. Tooling: `kb.ps1` from the project-memory skill.

## Keep it useful

Record only verified, non-obvious lessons likely to prevent important future mistakes: functional invariants,
significant workflows/contracts, consequential rationale and high-impact domain constraints or recurring traps.
Search first; do not duplicate code, design, instructions or existing entries. One concise entry per coherent lesson,
not per edit, file or iteration. Skip routine changes, test counts, transient build issues and marginal facts.

## Entry format

```markdown
---
id: K-042
kind: trap                 # decision | trap | constraint | defect | preference | domain
title: "Stop must not hold the state lock across the graceful-exit wait"
area: [Core]               # one or more of the areas in kb.config.json; detail goes in the title
status: active             # active | fixed | superseded | archived
supersedes: []             # ids this entry replaces
created: 2026-12-22
reviewed: 2026-12-22        # last time someone confirmed it is still true
work_item: 51230           # optional: the work item it came from
uncited: "..."            # only when nothing in the repository can be cited: why (preference, environment, other repo)
cites:                     # path + symbol (or test); never line numbers
  - path: src/Core/Supervisor.cs
    symbol: Supervisor.Stop
  - test: SupervisorTests.Stop_GuiProcess_ClosesItsWindowWithoutAKill
  - path: src/Core/DESIGN.md         # a document section: text of the heading, without its number
    symbol: Shutdown
---

**Fact:** what is true, with evidence (file, symbol, error code, observed behaviour).

**Why it matters:** the failure or cost if this is forgotten.

**Rejected:** (decisions) the alternatives considered and why each was not chosen.
```

## Rules

- Append, never rewrite the meaning of an entry (the fact). Maintenance fields change through `kb.ps1`: `reviewed`, citations (`cite`), and the status: `fixed` (with `fixed_by` when another entry
  records the fix), `superseded` (with `superseded_by`), `archived` (moved to `archive/` once its lesson lives
  elsewhere).
- One fact per entry. Evidence before interpretation. Written for a reader with no memory of the conversation.
- Cite by path and symbol so `kb.ps1 check` can verify the entry against the code; a broken citation on an active entry
  is an error. `stale` and `affected` are candidate lists, not instructions to re-read every match.
- Mark recorded defects fixed; create a separate lesson only if it meets the importance gate above.
- Review only claims plausibly invalidated by significant changes; `affected` (`-Staged` when relevant) is optional.
  Unchanged facts need no review-date refresh or ID lists. Routine and staging/commit-only tasks need no maintenance.
  Repair moved symbols with `kb.ps1 cite -Id <id> -Cite <new> -Remove <old>`.
- Never record secrets, credentials or patient data; `kb.ps1 check` warns on anything that looks like a key.
