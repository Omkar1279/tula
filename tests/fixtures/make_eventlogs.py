"""Make real Spark event logs for the golden tests: three tiny local jobs.

Needs Java 17 and PySpark, run through uv so nothing is installed globally:
    JAVA_HOME=$(brew --prefix openjdk@17) uv run --python 3.12 --with 'pyspark>=3.5,<3.6' \
        tests/fixtures/make_eventlogs.py tests/fixtures/eventlogs/spark35
Each Spark version keeps its own event-log defaults: 3.5 writes single uncompressed files,
4.x writes rolling zstd directories.
"""

import sys
import tempfile

from pyspark.sql import SparkSession
from pyspark.sql import functions as F  # noqa: N812  the name PySpark's own guide uses

out, data = sys.argv[1], tempfile.mkdtemp()


def session(name, log=True):
    # keep skew visible
    b = (
        SparkSession.builder.master("local[4]")
        .appName(name)
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.sql.autoBroadcastJoinThreshold", "-1")  # force shuffle joins
        .config("spark.sql.adaptive.coalescePartitions.enabled", "false")
    )
    if log:
        b = (
            b.config("spark.eventLog.enabled", "true")
            .config("spark.eventLog.dir", out)
            .config("spark.eventLog.logStageExecutorMetrics", "true")
            .config("spark.scheduler.listenerbus.eventqueue.capacity", "20000")
        )
    return b.getOrCreate()


# Input data, not logged: 2M facts with uniform and Zipf-like keys, plus a small dimension table.
s = session("setup", log=False)
(
    s.range(2_000_000)
    .select(
        "id",
        (F.col("id") % 1000).alias("k"),
        F.floor(F.pow(F.rand(1), 20) * 1000).cast("long").alias("zk"),
        F.rand(2).alias("v"),
    )
    .repartition(8)
    .write.parquet(f"{data}/facts")
)
s.range(1000).select(F.col("id").alias("k"), (F.col("id") % 7).alias("grp")).write.parquet(f"{data}/dims")
s.stop()

jobs = {
    "fixture_narrow": lambda f, d: f.filter("v > 0.5").select("id", "v"),
    "fixture_shuffle": lambda f, d: f.join(d, "k").groupBy("grp").agg(F.sum("v").alias("v")),
    "fixture_skewed": lambda f, d: f.join(d.withColumnRenamed("k", "zk"), "zk").groupBy("grp").count(),
}
for name, job in jobs.items():
    s = session(name)
    job(s.read.parquet(f"{data}/facts"), s.read.parquet(f"{data}/dims")).write.parquet(f"{data}/out_{name}")
    s.stop()
