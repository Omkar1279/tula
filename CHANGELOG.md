# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0, a minor version can change commands and the history file.

## [Unreleased]

### Changed

- The README says where to find an event log on each platform, and what to do with each answer.

## [0.1.1] - 2026-12-30

### Security

These matter if you read event logs that someone else could have changed.

- A log with an impossible number in it, such as an infinite memory size, was stored and broke every later look at the
  history. Such a log is now refused or never used.
- A job name could hold control characters, which the terminal obeyed, or line breaks, which forged lines of the report.
- A small archive could unpack to one line larger than memory, and a file name, a link or an executor's removal reason
  could keep Tula busy for ever.
- The folder that Tula makes for its history, which holds job names, is now closed to other users of the machine. To
  close one that 0.1.0 made: `chmod 700 ~/.tula`.
- The workflows run fixed versions of other people's actions, and the release no longer keeps its write token on disk
  while it builds.

### Fixed

- Tula now asks for the versions of `msgspec` (0.21) and `typer` (0.15.4) that it needs. With older ones, which 0.1.0
  allowed, it could end in a traceback.
- Reading a log takes no longer when the history holds many other jobs.
- The report leaves out the biggest waste when it would be 0%.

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

[Unreleased]: https://github.com/Omkar1279/tula/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/Omkar1279/tula/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Omkar1279/tula/releases/tag/v0.1.0
