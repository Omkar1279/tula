# Deslop: remove generated-looking code

Remove what a careful maintainer of this repository would not have written. Keep behaviour unchanged, and prefer small focused edits to rewrites.

## Remove

1. **Comments and docstrings** that restate the code, narrate a step ("# loop over the stages") or repeat the signature.
   - Remove "Args/Returns/Raises" sections.
   - Remove any docstring longer than the function it describes, unless it gives a formula or a citation.
2. **Defensive code** on trusted paths:
   - `try`/`except` around calls that can't fail in practice;
   - a broad `except Exception`;
   - `isinstance` checks the types already guarantee;
   - `x if x is not None else None`.
3. **Ceremony:**
   - redundant conversions such as `float(float(x))`, `list(sorted(...))`, `str(f"...")` or `dict(**d)`;
   - an f-string with no placeholder;
   - `== True` and `len(x) == 0` used for truth;
   - an `else` after `return` or `raise`;
   - a temporary variable used once on the next line.
4. **Names** that hide meaning, such as `data`, `result`, `info`, `obj`, `tmp`, `handle_*` or `process_*`, in new or changed code. Don't rename stable public API.
5. **Placeholders and speculation:**
   - commented-out code, `TODO`s with no owner or plan, and `pass` bodies;
   - parameters that are never used;
   - options added "for flexibility".
6. **Inconsistency with the file around it,** in quote style, import style, naming and how messages are written.

## Keep

Tula's comments carry the reasons behind the code. Keep any that gives a unit, a Spark default, a public source (`docs/model.md`), a boundary ("equal passes") or why a number is what it is. When in doubt, keep it.

In a public file, replace a citation of private material (a research note, a proposal section, a gate number) with the published term that CLAUDE.md names, or drop it if the comment stands without it.
