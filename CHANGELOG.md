# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0, a minor version can change commands and the history file.

## [Unreleased]

## [0.1.0] - 2026-12-29

The first release.

### Added

- One command. `tula <event log>` says where a Spark job's time went and whether one step fewer workers should cost
  less. It needs no settings, deadline or prices.
- Trials. The next log gets a verdict against the limit saved with the suggestion: keep it, go back, or can't tell yet.
  A step that failed isn't suggested again until the input size changes, its deadline is raised, or you pass `--retry`.
- The biggest cause of idle time, named first when it takes 30% of the time or more.
- Settings for each trial that keep the number of tasks the same on the smaller cluster.
- An optional deadline (`--sla`), and dollars (`--instance-type`) from the list prices of AWS, Azure and Google Cloud.
- Event logs from Spark 3.5 and 4: plain, zstd and rolling. A log that doesn't add up is named and never used.
- Plugins for other log sources, price lists and engines.
- An offline demo, and the 120 benchmark runs behind the published results.

[Unreleased]: https://github.com/Omkar1279/tula/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Omkar1279/tula/releases/tag/v0.1.0
