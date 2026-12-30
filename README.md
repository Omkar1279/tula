# Tula

**Is your Spark cluster bigger than the job needs?**

A smaller cluster runs longer, but you pay for fewer machines. Tula reads the event log of a run you already have and
says whether one step smaller should cost less. You try it once, give Tula the new log, and it says keep it or go back.

[![CI](https://github.com/Omkar1279/tula/actions/workflows/ci.yml/badge.svg)](https://github.com/Omkar1279/tula/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Omkar1279/tula)](https://github.com/Omkar1279/tula/releases)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**1. Give it a log.**

```text
$ tula logs/baseline

grid_shuffle: 45 s on 6 workers. Task slots were busy 70% of the time.
Biggest waste: driver working alone, 11%.

Try 4 workers: about 53–56 s, 11–17% cheaper.
It saves money if the run takes under 63.3 s.
...
```

**2. Run the job once on the smaller cluster, and give it that log.**

```text
$ tula work/trial

Keep 4 workers: the run took 54.1 s, under the 63.3 s limit, and cost 14% less than on 6.
...
```

These are real runs, from [the demo](examples/demo/README.md). Its settings allow only the sizes that were recorded. On
your job, a step is one worker, or a fifth of them from 10 workers up.

## Get started

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/):

```sh
uv tool install git+https://github.com/Omkar1279/tula@v0.1.1
tula my-eventlog
```

`pip install git+https://github.com/Omkar1279/tula@v0.1.1` works too. Tula is not on PyPI yet.

**No log at hand?** The demo needs no Spark and no cloud account:

```sh
git clone https://github.com/Omkar1279/tula.git
cd tula
sh examples/demo/run.sh
```

## Find your event log

It is the file that the Spark history server reads. Copy it to your machine: one file, or a folder whose name starts
with `eventlog_v2_`.

| Where you run Spark | Where the log is |
| --- | --- |
| Amazon EMR on EC2 | In HDFS. On the primary node: `hdfs dfs -get '/var/log/spark/apps/*<application id>*' .` |
| Google Cloud Dataproc | In the cluster's temp bucket, in a folder named `spark-job-history` |
| Anywhere with a history server | Download it from the list of applications. **It comes as a zip: unzip it first** |
| Anywhere else | In the folder that `spark.eventLog.dir` names. The Environment tab of the Spark UI shows it |

Plain Spark writes no log until you ask for one. Make the folder first, or the job won't start:

```sh
spark-submit --conf spark.eventLog.enabled=true --conf spark.eventLog.dir=file:///tmp/spark-events ...
```

## What to do with the answer

| Tula says | Do this |
| --- | --- |
| **Try 5 workers** | Make the cluster that size and run the same job once, with the settings Tula prints. Pick a run that is allowed to finish late |
| **Keep 5 workers** | Stay there. After a trial, Tula also looks at the next step down |
| **Go back to 6 workers** | The trial cost more, missed your deadline or failed. Tula won't suggest it again unless the input size or the deadline changes |
| **Can't tell yet** | Something else changed too, or the log is damaged. Run the same size once more |

The answer also names the biggest reason that workers sat idle, such as the driver working alone or one long task. When
that comes first, it took 30% of the time or more: fix it before the cluster's size.

## Everyday commands

| To | Run |
| --- | --- |
| Check every job in a folder of logs | `tula spark-events/` |
| Pick one of those jobs, and save its trial | `tula --job daily_orders` |
| See dollars, at AWS, Azure or Google Cloud list prices | `tula my-eventlog --instance-type m5.xlarge` |
| Stay inside a deadline | `tula my-eventlog --sla 2h` |
| Look without saving anything | `tula my-eventlog --dry-run` |
| See how the numbers were made | `tula my-eventlog --explain` |
| See all your jobs and how their trials went | `tula` |
| Try a step again after it failed | `tula --job daily_orders --retry` |

To set these once for each job, use a [`tula.toml`](docs/configuration.md#tulatoml).

## Will it work for my job?

| Yes | Not yet |
| --- | --- |
| Spark 3.5 or 4 | Databricks logs |
| Batch jobs | Streaming and GPU jobs |
| A cluster of a fixed size | Clusters that scale by themselves, and serverless Spark |
| A job that runs again under the same name | A job whose name changes on every run |

## Is it safe to run?

- **It only reads logs.** It never changes a cluster or a job, and you make every change yourself.
- **Nothing leaves your machine.** It doesn't read SQL text or query plans. It keeps job names, sizes, times and a short
  list of Spark settings in `~/.tula/history.db`.

## How far can I trust it?

Your own trial run is the real test. In our benchmark Tula suggested all 34 steps down that it could, and all 34 were
cheaper. That isn't proof for your job: they were small synthetic jobs on Google Cloud, where a smaller cluster always
cost less, so they don't show that Tula refuses a bad step. [Limitations](docs/limitations.md) has the details.

Tula is young, so expect changes between versions. If you try it on a real job,
[tell us how it went](https://github.com/Omkar1279/tula/issues/new?template=prediction_accuracy.yml), above all if it
went wrong.

## Learn more

- [How the numbers are made](docs/model.md)
- [Configuration](docs/configuration.md): prices, deadlines, billing
- [Limitations, and what it was tested on](docs/limitations.md)
- [How the code is organized](docs/architecture.md) and [how to contribute](CONTRIBUTING.md)
- [Changes](CHANGELOG.md)

Licensed under [Apache-2.0](LICENSE).
