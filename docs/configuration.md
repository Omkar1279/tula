# Configuration

Tula accepts Spark event logs as plain JSON lines, compressed zstd, or Spark rolling-log directories. A complete fixed-executor run is needed to recommend a trial. Event logs do not record the cloud machine type: provide `--instance-type`, `instance_type` in `tula.toml`, or a job-specific value. Run `tula --help` and `tula COMMAND --help` for options.

```toml
db = "tula.db"
prices = "gcp-us-central1"
instance_type = "n2-standard-4"
workers = [2, 3, 4, 5, 6]
billing = "window"
# max_vcpus = 32
# master = "n2-standard-4"
# billing = "lifecycle"
# cluster_overhead_s = 275

[jobs.daily_orders]
sla_s = 7200
```

`workers` is the list of counts to enumerate; gaps are allowed. With no list, Tula considers counts from the platform minimum through the current count. A recommendation only downsizes. `max_vcpus`, when set, includes master nodes. The machine type and executor layout are taken from the source run and held fixed for worker-count trials. Tula screens task memory but does not prove disk or output feasibility.

`window` prices only application runtime on an existing cluster, without a minimum. `lifecycle` prices a dedicated cluster from provisioning through teardown and requires `cluster_overhead_s`; the price file's minimum applies. `window+min` is the interim default, applying the minimum to application runtime; it is neither a pure window nor a true lifecycle basis. Specify a basis that matches your economics. `master` names a different master machine type; otherwise it is priced as the worker type. Bundled prices are dated on-demand examples. They omit disks, storage, discounts, idle time and retries.

A command-line value takes precedence over the matching `tula.toml` setting. Job-specific SLA and instance type override global defaults; `ingest --instance-type` overrides both. `recommend --sla` and `--margin` override the configured SLA and empirical default margin. `--db` selects a separate history. `--dry-run` and `accuracy` open that history read-only. Keep configuration and database paths explicit when running more than one job or environment.

Only the version 2 SQLite history schema is supported. Tula checks existing files before write commands and read-only commands, and refuses older or structurally different schemas without changing them. Keep an old database as a backup and reingest its event logs into a new `--db` path; Tula does not migrate historical predictions automatically.
