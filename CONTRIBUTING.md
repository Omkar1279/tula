# Contributing

Thank you for helping. The most useful contribution now is [the result of a real trial](#sharing-a-result), above all
one that went wrong.

**Never share credentials, customer data or a raw event log.** Logs can hold SQL, host names, paths, user names and
secrets.

## Set up

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/Omkar1279/tula.git
cd tula
uv sync --frozen
uv run --frozen pytest -q
sh examples/demo/run.sh
```

[Architecture](docs/architecture.md) shows what each file does, which file to edit for a change, and the rules that must
hold.

## Make a change

1. **Open an issue first** if the change is more than a small fix. For a bug, include the command, what you expected and
   what you got.
2. **Work on a branch**, and keep it to one change. Add a test that fails without it.
3. **Run the checks.** CI runs these too, and also tests the plugin template, Python 3.14 and the oldest dependencies
   that `pyproject.toml` allows:

   ```sh
   uv run --frozen pytest -q
   uv run --frozen python benchmarks/replay.py
   sh examples/demo/run.sh
   uvx ruff@0.17.8 check .
   uvx ruff@0.17.8 format --check .
   ```

4. **Open a pull request** that says why the change is needed, and add a line to `CHANGELOG.md` under Unreleased.

If you changed what Tula prints, run `TULA_REGEN=1 uv run --frozen pytest tests/test_cli.py tests/test_demo.py` and read
the diff of the expected output.

Don't change when a step is suggested because it looks better on the published runs. That takes new runs.

## Sharing a result

Open a [forecast result](https://github.com/Omkar1279/tula/issues/new?template=prediction_accuracy.yml) with what `tula`
printed for the suggestion and for the trial. Check it for names you don't want public: it includes the job's name.

## Release a version

1. In one pull request, set `version` in `pyproject.toml`, run `uv lock`, and move the Unreleased notes in `CHANGELOG.md`
   under the new version and date. Update the version in the README's install command.
2. After it is merged, tag that commit: `git tag -a v0.2.0 -m "Tula 0.2.0"`, then `git push origin v0.2.0`.
3. The release workflow runs the tests, builds the package and publishes the GitHub release with those notes.
