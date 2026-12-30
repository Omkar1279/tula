# Configuration

Tula needs no settings. Everything here is optional.

## Options

| Option | What it does | Without it |
| --- | --- | --- |
| `--sla 2h` | A deadline: `85s`, `120m` or `2h`. `none` drops it | The job's `sla_s` in `tula.toml`, else the last one you gave for the job |
| `--instance-type m5.xlarge` | The workers' machine type, which adds dollars | `tula.toml`, else the last one given for the job |
| `--margin 10%` | How much slower than the forecast a run may be and still meet the deadline | 20–28%, by kind of job |
| `--job NAME` | Answer for this job only, and save its trial | Every job in the logs |
| `--retry` | Forget the job's failed trials, and start from its latest run even if other settings changed | They still count |
| `--dry-run` | Answer, and save nothing | The runs and the suggestion are saved |
| `--explain` | Show how the numbers were made | |
| `--db FILE` | The history file | `db` in `tula.toml`, else `~/.tula/history.db` |
| `--config FILE` | The settings file | `tula.toml` in the current folder, if there is one |

With several jobs in one call, each gets one line and no trial is saved. Name one with `--job` to save its trial.

## tula.toml

```toml
db = "~/.tula/history.db"
instance_type = "m5.xlarge"   # the machine type of every job without its own
prices = "aws-eu-west-1"      # a cloud and its region
workers = [2, 4, 8]           # the only worker counts to suggest

[jobs.daily_orders]
sla_s = 7200                  # its deadline, in seconds
instance_type = "r5.2xlarge"
```

An option on the command line wins over `tula.toml`.

## Prices

Without a machine type, Tula counts machines: cost is runtime × (workers + one master). When every machine costs the
same, that gives the same percentages as real prices do.

With one, it uses the cloud's list price. The spelling of the type picks the cloud, and the region is `aws-us-east-1`,
`azure-eastus` or `gcp-us-central1` until `prices` names another. A name Tula doesn't have prints the ones it has.

| Cloud | A machine's price | Smallest cluster suggested |
| --- | --- | --- |
| AWS | EC2 plus the EMR fee, for the types EMR offers | 1 worker |
| Azure | The virtual machine only. HDInsight and Synapse charge more on top | 1 worker |
| Google Cloud | Compute Engine plus the Dataproc fee | 2 workers |

Prices are for Linux, on demand, in US dollars, on the date shown in the report. They leave out disks, storage and
discounts. A discount that is the same share of every machine's price changes the dollars but no percentage. For other
prices, write a [price plugin](../examples/plugin-template/README.md).

If the master is another type than the workers, name it: `master = "m5.large"`.

## Billing

By default a run costs its runtime. That fits a cluster that runs anyway, and it is the careful choice for a cluster
created for each run: counting start-up time as well only makes a smaller cluster look cheaper.

To count it, say how many seconds are billed outside the application, for start-up and shutdown:

```toml
billing = "lifecycle"
cluster_overhead_s = 275
```

The price list's minimum charge then applies too: 60 seconds on AWS and Google Cloud.

## The history

It is one SQLite file, by default in your home folder, so that a trial finds its suggestion from any folder. It also
keeps the last `--sla` and `--retry` of each job. A history from another version of Tula is refused and left unchanged.
Keep it as a backup, and read your logs into a new one.
