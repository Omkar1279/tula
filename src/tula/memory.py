"""Would the job's tasks still fit in memory on fewer workers? Spark makes some partitions bigger when a cluster has
fewer slots, unless its settings say otherwise, and a bigger partition needs more memory per task."""

import math

from .schema import DEFAULTS, RESERVED_MEMORY, Stage, WorkloadProfile

HEADROOM = 0.8  # share of a task's execution memory that a grown task may use


def tasks(s: Stage, p: WorkloadProfile, workers: int) -> int:
    """A stage's task count on this many workers, by Spark's rules. It splits files into min(maxPartitionBytes, max(open
    cost, total / slots)). It merges shuffle partitions up to the advisory size, or with parallelismFirst, its default,
    to max(min(advisory, bytes / slots), 1 MB). Other stages keep their count."""
    k, c, setting = s.tasks_done, p.config, DEFAULTS | p.extensions.get("spark", {})
    slots, before = max(c.slots * workers // c.workers, 1), max(c.slots, 1)
    if slots == before:
        return k
    if s.input_bytes:
        # Bytes the splits covered: k full splits, or k open costs when the slots set the count; never under bytes read.
        total = max(s.input_bytes, k * (c.input_split_bytes if k > before else setting["open_cost_bytes"]))
        return math.ceil(total / min(c.input_split_bytes, max(setting["open_cost_bytes"], total / slots)))
    if s.shuffle_read_bytes and setting.get("coalesce", True) and setting.get("parallelism_first", True):
        size = max(min(c.shuffle_partition_bytes, s.shuffle_read_bytes / slots), setting["min_partition_bytes"])
        return min(max(1, math.ceil(s.shuffle_read_bytes / size)), setting["shuffle_partitions"])
    return k


def fits(p: WorkloadProfile, workers: int) -> bool:
    """Whether each stage's largest task, grown with its partition, stays under HEADROOM of the execution memory a task
    gets. A stage that spilled to disk, or whose log lacks its task memory, never gets bigger tasks."""
    c, fraction = p.config, (DEFAULTS | p.extensions.get("spark", {}))["memory_fraction"]
    per_task = (c.executor_memory_gib * 2**30 - RESERVED_MEMORY) * fraction / c.cores_per_executor
    for s in p.stages:
        if not s.tasks_done or not (s.input_bytes or s.shuffle_read_bytes):
            continue
        grow = s.tasks_done / tasks(s, p, workers)
        if grow <= 1:
            continue
        if s.spill_disk_bytes or (s.shuffle_read_bytes and not s.peak_memory_max_bytes):
            return False
        # One partition over the target size is a hot key: merging the others doesn't make it bigger.
        largest = s.shuffle_read_bytes and s.size_deciles[-1] * s.shuffle_read_bytes / s.tasks_done
        if largest <= c.shuffle_partition_bytes and s.peak_memory_max_bytes * grow > HEADROOM * per_task:
            return False
    return True
