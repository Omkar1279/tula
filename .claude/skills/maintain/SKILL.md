---
name: maintain
description: Tula's maintenance pass. It simplifies, deslops and optimises code, tests and benchmarks without changing behaviour, then reviews and validates the result. Use it when asked to maintain, clean up, simplify, deslop, refactor or optimise Tula code.
argument-hint: "[path | deslop | optimize]"
disallowed-tools: Agent
---

# /maintain

Arguments: `$ARGUMENTS`

## Choose what to run

| Argument | Scope | Roles for step 2 of the flow |
| --- | --- | --- |
| none | `src/tula`, `tests`, `benchmarks` and `examples` | architect, simplifier, deslop, optimizer |
| `deslop` | the whole scope | deslop |
| `optimize` | the whole scope | optimizer |
| a path | that file or folder | architect, simplifier, deslop, optimizer |

Every mode runs the whole flow; the argument narrows only step 2.

## Rules

- **Work in this conversation only.** Use no subagents, delegation, forked context, workflows or `/simplify`.
- **Follow the references.** CLAUDE.md already loads [the coding standards](references/coding-standards.md) and [the invariants](references/invariants.md); every role applies both.
- **Take one role at a time.** Read the role's file, work through its checklist on the scope, then move to the next role.
- **Make small batches.** Each batch is one idea in one or a few files. After each batch, run the validator's "Verify" step. If an output changed, undo the batch.
- **Build on the user's work.** Uncommitted changes are theirs: refactor on top of them, and never revert, stash, reset or overwrite them. Don't commit or push.

## Flow

1. Run [validator](roles/validator.md) "Baseline".
2. Run the argument's roles, in this order:
   - [architect](roles/architect.md)
   - [simplifier](roles/simplifier.md)
   - [deslop](roles/deslop.md)
   - [optimizer](roles/optimizer.md)
3. Run [reviewer](roles/reviewer.md) on the whole diff. Then make a second simplifier pass over the hunks it kept: often two of them merge, or a helper they share becomes unnecessary.
4. Run [validator](roles/validator.md) "Final".
