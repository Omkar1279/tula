# How the numbers are made

`tula --explain` prints these numbers for your own job. The example here is the demo's first run: 45.2 s on 6 workers,
with 4 task slots each.

## Runtime

Some of a run gets slower on fewer workers and some doesn't. So Tula splits the runtime into a fixed part and a part
that is shared among the workers:

$$T(N) = B + \frac{W}{s \cdot N}$$

- `W` is the time of all tasks added up, without warm-up: 352 task-seconds.
- `s` is the slots per worker: 4.
- `B` is what is left of the measured runtime: 45.2 − 352 / (4 × 6) = 30.5 s. The driver working alone is part of it.

On 5 workers, that is 30.5 + 352 / 20 = 48.1 s.

**The range.** The first tasks of each executor are slower, mostly because the JVM is still compiling. In this run that
took 168 task-seconds. Read as a fixed delay, it gives 48.1 s. Read as work to share, it gives 49.5 s. The two ends are
the range. It isn't a statistical interval, and a run can fall outside it.

With several runs at the same configuration, on about as much input, each end is the median over them.

**What it leaves out.** The number of tasks changing with the cluster, a long task that no number of workers shortens,
cached data that no longer fits, and one cluster being slower than another.

## Cost

Cost is runtime × (workers + one master). A step down has to be cheaper at the slow end of the range:

- Now: 45.2 s × 7 machines = 316 machine-seconds.
- On 5 workers: 49.5 s × 6 = 297, which is 6% less. At 48.1 s it is 9% less.

**The limit** is the runtime at which the smaller cluster costs as much as now: 316 / 6 = 52.7 s. A run that takes
less saves money. It is saved with the suggestion, and the trial is judged against it.

With prices, each machine counts at its price per hour. With a start-up time or a minimum charge, those are added to
both sides.

## When a step is suggested

One step is one worker, or a fifth of them from 10 workers up. All of these have to hold:

1. The slow end costs less than now.
2. The tasks still fit in memory. Spark can make partitions bigger on a smaller cluster, so Tula scales each stage's
   largest task and allows it 80% of the memory a task gets. A stage that already spilled to disk may not grow at all.
3. With a deadline, the slow end plus a margin meets it. The margin is 20–28% by kind of job, from 81 runs on one Google
   Cloud setup. It isn't a guarantee.

## Judging the trial

The trial is the first run of the job, at the suggested count, that started after the suggestion.

| Verdict | When |
| --- | --- |
| Keep | It finished under the limit, and in time if there is a deadline |
| Go back | It reached the limit, missed the deadline, or failed |
| Can't tell yet | Something else changed too, or the log is damaged. Run the same count once more |

**Input size** is seldom the same twice. So the cost is judged twice: on the runtime as measured, and on that runtime
divided by the change in input. The truth is between the two. If they disagree, Tula can't tell yet.

**A step that failed** isn't suggested again until the input size leaves 0.8 to 1.25 times what it was, the deadline it
missed is raised or dropped, or you pass `--retry`.

One run is one run. Two runs of the same job usually differ by about 6%, so watch a few more before counting on a
smaller saving than that.

## Idle time

A slot is idle when no task runs on it. For every moment that a slot was idle, the first cause that fits counts:

| Cause | What the log shows |
| --- | --- |
| Driver working alone | No stage is running |
| Tasks waiting to start | A running stage has tasks that haven't started |
| One long task | A running stage's longest task takes over 5 times its median |
| Too few tasks | The running stages have fewer tasks than there are slots |
| Last tasks finishing | None of the above |

The biggest is shown, unless it would be 0%. From 30% of the time it comes first, because then the number of workers
isn't the main problem.

## The settings for a trial

They repeat the executors' size and the partition sizes of the last run. Spark also takes two settings from the size of
the cluster, which would change the number of tasks on a smaller one: `spark.sql.files.minPartitionNum` and
`spark.sql.adaptive.coalescePartitions.minPartitionNum`. The trial fixes both at what the last run used.
`spark.default.parallelism` is left alone, because setting it changes jobs that use RDDs. With dynamic allocation on,
only its upper limit changes.
