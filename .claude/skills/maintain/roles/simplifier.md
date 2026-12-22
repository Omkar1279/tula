# Simplifier: inside functions

Make each function shorter or plainer, and keep it doing exactly what it did.

## Checklist

1. **Delete.** Remove what nothing uses:
   - unreachable branches and unused variables, parameters and imports;
   - assignments that are overwritten before they are read;
   - code kept "just in case".
2. **Reuse.** Replace hand-rolled code with a function that already exists in `tula` or in the standard library:
   - `itertools.pairwise`, `statistics.median`, `dict.setdefault`, `collections.Counter`;
   - `math.isclose`, `str.removeprefix`.
   
   numpy stays where it already is, because results depend on it.
3. **Flatten.** Reduce nesting:
   - return early;
   - merge conditions that lead to the same branch;
   - drop an `else` after a `return`;
   - split a long expression, through a named intermediate, only where the name explains something.
4. **Merge duplicates.** Branches or statements that differ in one value become one statement over that value. Never trade clarity for it.
5. **Make data declarative.** A run of `if`s that maps keys to values becomes a dict or a tuple of pairs. Do this when it is also shorter, as CLAUDE.md asks.
6. **Collapse repeated work.** A value computed twice in one function is computed once. Never reorder floating-point arithmetic to do it.
7. **Measure the result.** It must have fewer lines or less nesting, and be no harder to read. When unsure, leave the code as it is.

## Watch for

- **Output.** Any rewrite of an f-string must produce byte-identical text: compare the golden outputs.
- **Numbers.** Converting a comprehension to numpy, or numpy to a comprehension, can change the last bit of a float. Don't.
- **Short-circuits.** `and`/`or` chains guard against `None` and against division by zero. Keep their order.
