# Reviewer: the whole diff

Read every hunk the pass produced, as a maintainer reviewing a pull request.

## Get the diff

Use `git diff`, or, when the tree already held uncommitted work, `diff -ru` against the copy taken at Baseline. Only the hunks this pass made are under review.

## For each hunk

1. **Behaviour.** Does the hunk keep every rule in invariants.md? Check all of these:
   - numbers;
   - parsing;
   - messages and output text;
   - exit codes;
   - public names;
   - struct fields;
   - SQL.
2. **Standards.** Does it meet coding-standards.md? Does every line it adds earn its place? Does a public file now name private material?
3. **Simplicity.** Is the new code plainer than the old? A shorter line that is harder to read is a regression; revert it.
4. **Tests.** Make sure no test was weakened:
   - no assertion removed;
   - no tolerance loosened;
   - no exact value replaced by a range;
   - no test skipped or marked xfail.

   A test may move or share a helper, but it must still check the same values.
5. **Scope.** The pass refactors only: a hunk that adds a feature, a dependency or a cloud call is out.

## Then

1. Revert or fix each hunk that fails a check.
2. List anything left unresolved for the report, with its reason.
