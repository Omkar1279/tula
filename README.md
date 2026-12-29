# Tula

Can your Spark job run with fewer workers?

Give Tula the event log of a finished run. It says where the time went, and whether one worker fewer should cost less.
Try that once and give Tula the new log: it says keep it, or go back.

[![CI](https://github.com/Omkar1279/tula/actions/workflows/ci.yml/badge.svg)](https://github.com/Omkar1279/tula/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Omkar1279/tula)](https://github.com/Omkar1279/tula/releases)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

```text
$ tula my-eventlog

grid_shuffle: 45 s on 6 workers. Task slots were busy 70% of the time.
Biggest waste: driver working alone, 11%.

Try 5 workers: about 48–50 s, 6–9% cheaper.
It saves money if the run takes under 52.7 s.
...
3. Then run: tula <the new log>
```

Then, with the log of a run on fewer workers:

```text
$ tula my-next-eventlog

Keep 4 workers: the run took 54.1 s, under the 63.3 s limit, and cost 14% less than on 6.
One run doesn't prove a lasting saving. Check that the output is right, and keep the settings it ran with.
```

Both come from real runs. The second is [the demo](examples/demo/README.md), which has runs on 6 and 4 workers.

## Install

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/):

```sh
uv tool install git+https://github.com/Omkar1279/tula@v0.1.0
```

`pip install git+https://github.com/Omkar1279/tula@v0.1.0` works too. Tula is not on PyPI yet.

## Use it

1. **Get an event log.** Spark writes one when `spark.eventLog.enabled` is `true`, to the folder in
   `spark.eventLog.dir`. EMR and Dataproc turn it on for you. Copy the file or the folder to your machine.
2. **Run `tula <event log>`.** It needs no settings, no deadline and no prices.
3. **Try the suggestion once.** Make the cluster that size and run the same job with the settings it prints.
4. **Run `tula <the new log>`.** It compares the run with the limit it saved, then looks at the next step.

`tula` alone shows every job and its trials. These options add to the answer:

| Option | What it does |
| --- | --- |
| `--instance-type m5.xlarge` | Adds dollars. Logs don't record the machine type. AWS, Azure and Google Cloud list prices are included |
| `--sla 2h` | Adds a deadline that the smaller cluster has to meet too |
| `--job NAME` | Answers for one job, when a folder holds several |
| `--retry` | Suggests a step again after it failed |
| `--dry-run` | Answers and saves nothing |

`tula --help` lists the rest, and [configuration](docs/configuration.md) explains them.

## What it does with your data

Tula runs on your machine, sends nothing anywhere and never changes a cluster or a job. It doesn't read SQL text or
query plans. It stores job names, sizes, times and a short list of Spark settings, in `~/.tula/history.db`.

## Will it work for my job?

**Yes, if** it is a batch job that runs again and again, on a cluster of a fixed size, with Spark 3.5 or 4.

**Not yet** for Databricks logs, streaming, GPUs, clusters that scale by themselves, serverless Spark, or jobs whose
name changes on every run.

**How well it was tested.** On 34 steps down in our own benchmark, Tula suggested all 34, and all 34 were cheaper. That
isn't proof for your job: these were small synthetic jobs on Google Cloud, and a smaller cluster always cost less there,
so they don't show that Tula refuses a bad step. Your trial run is the real test. [Limitations](docs/limitations.md) has
the details.

## Learn more

- [How the numbers are made](docs/model.md)
- [Configuration](docs/configuration.md): prices, deadlines, billing
- [Limitations, and what it was tested on](docs/limitations.md)
- [How the code is organized](docs/architecture.md) and [how to contribute](CONTRIBUTING.md)
- [Changes](CHANGELOG.md)

Tula is young: expect changes between versions. It is licensed under [Apache-2.0](LICENSE).
