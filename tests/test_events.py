"""Finding event logs and reading their lines."""

import msgspec
import pytest
import zstandard

from samples import edited, log_file, whole
from tula import events, spark
from tula.events import find_logs, read_lines


def test_rolling_zstd_log_matches_the_plain_file(tmp_path):
    src = log_file("fixture_shuffle")
    lines = src.read_bytes().splitlines(keepends=True)
    folder = tmp_path / f"eventlog_v2_{src.name}"
    folder.mkdir()
    (folder / f"appstatus_{src.name}").touch()
    step = len(lines) // 11 + 1  # 11 files, so events_10 must come after events_2
    for n, i in enumerate(range(0, len(lines), step), 1):
        chunk, z = lines[i : i + step], zstandard.ZstdCompressor()
        half = len(chunk) // 2  # two zstd frames per file
        (folder / f"events_{n}_{src.name}.zstd").write_bytes(
            z.compress(b"".join(chunk[:half])) + z.compress(b"".join(chunk[half:]))
        )
    logs, _ = find_logs([tmp_path])
    assert msgspec.to_builtins(spark.collect(logs[0])) == msgspec.to_builtins(spark.collect([src]))


def test_a_broken_archive_is_one_unusable_log(tmp_path):
    archive = zstandard.ZstdCompressor().compress(log_file("fixture_shuffle").read_bytes())
    (tmp_path / "app-1.zstd").write_bytes(archive[:2000] + b"\0" * 100 + archive[2100:])
    with pytest.raises(ValueError, match="not a readable zstd archive"):
        spark.collect([tmp_path / "app-1.zstd"])


def test_running_and_unsupported_logs_are_skipped(tmp_path):
    (tmp_path / "app-1.inprogress").touch()
    (tmp_path / "app-2.lz4").touch()
    running = tmp_path / "eventlog_v2_app-3"
    running.mkdir()
    (running / "appstatus_app-3.inprogress").touch()
    logs, skipped = find_logs([tmp_path])
    assert logs == [] and sorted(p.name for p, _ in skipped) == ["app-1.inprogress", "app-2.lz4", "eventlog_v2_app-3"]


@pytest.mark.parametrize(
    "keep, words",
    [
        ({1: "", 3: ""}, "part 2 of this rolling log is missing"),
        ({2: "", 3: ""}, "part 1 of this rolling log is missing"),
        ({2: ".compact", 3: ""}, "Spark compacted this log"),
        ({}, "this rolling log has no events file"),
    ],
)
def test_a_rolling_log_with_parts_gone_is_skipped(tmp_path, keep, words):
    """Compaction, off by default, drops the events of finished jobs: the runtime stays and the work vanishes."""
    lines = edited(tmp_path, whole).read_bytes().splitlines(keepends=True)
    folder = tmp_path / "eventlog_v2_app"
    folder.mkdir()
    for n, suffix in keep.items():
        (folder / f"events_{n}_app{suffix}").write_bytes(b"".join(lines[(n - 1) * 20 : n * 20]))
    logs, skipped = find_logs([folder])
    assert not logs and len(skipped) == 1 and words in skipped[0][1]


def test_a_folder_the_user_names_is_read_whatever_its_name(tmp_path):
    """Hidden files inside a folder are left out, such as a file manager's."""
    log = log_file("fixture_shuffle").read_bytes()
    hidden = tmp_path / ".logs"
    hidden.mkdir()
    for name in ("app-1", ".app-2"):
        (hidden / name).write_bytes(log)
    assert find_logs([hidden]) == ([[hidden / "app-1"]], [])


def test_a_folder_that_cannot_be_opened_does_not_stop_the_others(tmp_path):
    (tmp_path / "app-1").write_bytes(log_file("fixture_shuffle").read_bytes())
    closed = tmp_path / "closed"
    closed.mkdir(mode=0o000)
    logs, skipped = find_logs([tmp_path])
    closed.chmod(0o700)
    assert logs == [[tmp_path / "app-1"]] and skipped == [(closed, "Permission denied")]


def test_a_part_number_can_not_make_tula_count_for_ever(tmp_path):
    folder = tmp_path / "eventlog_v2_app"
    folder.mkdir()
    for n in (1, 10**15):
        (folder / f"events_{n}_app").touch()
    assert find_logs([folder]) == ([], [(folder, "part 2 of this rolling log is missing")])


def test_a_folder_linked_inside_itself_is_read_once(tmp_path):
    """Two such links would double the paths at each level."""
    (tmp_path / "log").touch()
    for name in ("a", "b"):
        (tmp_path / name).symlink_to(tmp_path)
    assert find_logs([tmp_path]) == ([[tmp_path / "log"]], [])


@pytest.mark.parametrize("name", ["log", "log.zstd"])
def test_a_line_without_an_end_is_read_in_pieces(tmp_path, monkeypatch, name):
    """A small archive can hold a line larger than the machine's memory."""
    monkeypatch.setattr(events, "LONGEST_LINE", 4)
    data = b"ab\n0123456789\n"
    (tmp_path / name).write_bytes(zstandard.ZstdCompressor().compress(data) if name.endswith("zstd") else data)
    assert list(read_lines([tmp_path / name])) == [b"ab\n", b"0123", b"4567", b"89\n"]
