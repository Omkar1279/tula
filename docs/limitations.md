# Limitations

## What Tula can't do

| It can't | Because |
| --- | --- |
| Suggest more workers, or another machine type | Only fewer workers were checked |
| Size a job before its first run | It starts from a finished run |
| Judge a cluster that scales by itself, or serverless Spark | The cost assumes that every worker is paid for throughout, and a log can't show otherwise |
| Read Databricks logs | They have no end event and other names. They are skipped, with the reason |
| Forecast streaming, GPU runs, more than one CPU per task, or executors spread unevenly over the workers | It says "can't tell" |
| Follow a job whose Spark name changes on every run | A trial is matched by the job's name |
| Check that the output is right | Compare it yourself after a trial |

**Cached data is a blind spot.** In one local test, a job with a large cache ran 2.9 times longer on half the workers.
The forecast can't see that coming. The trial shows it after one run.

**A log can look fine and not be.** Tula checks that a log agrees with itself, and refuses one with events missing or
repeated, impossible times, or a failed job or query. It can't notice a program that failed outside Spark, or an end time
that was written too late.

**A cost isn't an invoice.** It leaves out disks, storage, discounts and network traffic.

## What it was tested on

`benchmarks/replay.py` repeats the first two rows from the [published runs](../benchmarks/README.md).

| Test | Result |
| --- | --- |
| 34 steps down between runs that both happened | All 34 suggested, all 34 cheaper, by 9% to 45%. The slowest took 20% longer |
| How far off those forecasts were | 9% on average. For one worker fewer on the same cluster, 5% |
| Idle time in 81 runs | One long task named in all 27 runs of a job made skewed on purpose, and no cause over 30% in the other 54 |

**What this doesn't show:**

- **Saying no.** A smaller cluster was always cheaper on these jobs, so no suggestion could have been wrong. They don't
  show that Tula refuses a step that costs more.
- **Your kind of job.** These are four synthetic jobs of 34 to 218 seconds, on Google Cloud, on one machine type and at
  most 6 workers. Larger clusters, AWS and Azure are untested.
- **A clean comparison.** In the first 81 runs each worker count had a cluster of its own, and the same work differed by
  31% between clusters, as the median of nine setups. The other 36 runs resized the same two.
- **The deadline margin.** It comes from the same 81 runs, so it hasn't been tested on others.

If you run a trial, [tell us how it went](https://github.com/Omkar1279/tula/issues/new?template=prediction_accuracy.yml).
Results that went wrong are the most useful.
