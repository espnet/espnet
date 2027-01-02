"""Tests for the leaderboard job with an in-memory store (no network access)."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from espnet3.bin.leaderboard.command import (
    _run_update,
    add_arguments,
    load_subtask_map,
)
from espnet3.bin.main import main
from espnet3.publication.leaderboard import (
    UNAVAILABLE,
    HubModelFetcher,
    HubStore,
    LeaderboardError,
    ModelFiles,
    ModelUnavailable,
    SubtaskMap,
    Table,
    apply_request_status,
    check_tables,
    fit_row,
    process_requests,
    rename_columns,
    train_files,
)

DATA = Path(__file__).parent / "leaderboard_data"
RAWNET3 = "espnet/voxcelebs12_rawnet3_espnet3"
BSRNN = "espnet/urgent25_snoar_supervised_commercial_bsrnn"
SUBTASKS = SubtaskMap(
    {"esp2_spk": "spk"},
    [{"task": "spk", "test_set": "vox1_o", "subtask_id": "vox1_o", "columns": {}}],
)
NOW = "2026-12-08T00:00:00Z"

REQUEST_TYPES = {
    "model_id": "string",
    "reviewed": "bool",
    "date_review": "string",
    "commit_version": "string",
    "valid_repo": "bool",
    "need_review": "bool",
}
VOX1_O_TYPES = {
    "model_id": "string",
    "system": "string",
    "params": "string",
    "url": "string",
    "vox1_o:EER": "double",
    "vox1_o:minDCF": "double",
}


def request(model_id, **fields):
    row = {
        "model_id": model_id,
        "reviewed": False,
        "date_review": "",
        "commit_version": "",
        "valid_repo": True,
        "need_review": True,
    }
    row.update(fields)
    return row


class FakeStore:
    """The leaderboard dataset as tables in memory; records every write."""

    def __init__(self, tables):
        self.tables = tables
        self.writes = []

    def read_table(self, config):
        if config not in self.tables:
            raise LookupError(f"no config {config!r}")
        return copy.deepcopy(self.tables[config])

    def write_table(self, config, table, message):
        self.writes.append(config)
        self.tables[config] = copy.deepcopy(table)

    def update_table(self, config, update, message):
        new = update(self.read_table(config))
        if new is not None:
            self.write_table(config, new, message)
        return new is not None


class FakeHub:
    """Model repositories by id; a value that is an exception is raised."""

    def __init__(self, models):
        self.models = models

    def __call__(self, model_id):
        model = self.models.get(model_id)
        if model is None:
            raise ModelUnavailable(f"model repository {model_id} does not exist")
        if isinstance(model, Exception):
            raise model
        return model


def rawnet3(sha="902621e3f6df946c02fc4dcc7d0add9417c6e170", text=None):
    return ModelFiles(
        sha=sha,
        meta={"system": "esp2_spk"},
        metrics_text=text
        or (DATA / "voxcelebs12_rawnet3_espnet3.metrics.json").read_text(),
        readme="- Total parameters: `28,532,866`\n",
    )


def make_store(*requests):
    return FakeStore(
        {
            "request_db": Table(list(requests), dict(REQUEST_TYPES)),
            "vox1_o_db": Table([], dict(VOX1_O_TYPES)),
        }
    )


def run(store, hub, dry_run=False):
    return process_requests(
        "me/leaderboard_test",
        dry_run=dry_run,
        subtask_map=SUBTASKS,
        store=store,
        fetch=hub,
        now=NOW,
    )


# --------------------------------------------------------------------------- #
# The brief's requirements
# --------------------------------------------------------------------------- #
def test_rawnet3_is_listed_and_its_request_reviewed():
    store = make_store(request(RAWNET3))
    report = run(store, FakeHub({RAWNET3: rawnet3()}))
    assert report.errors == []
    assert store.tables["vox1_o_db"].rows == [
        {
            "model_id": RAWNET3,
            "system": "esp2_spk",
            "params": "29",
            "url": "https://huggingface.co/" + RAWNET3,
            "vox1_o:EER": 0.755,
            "vox1_o:minDCF": 0.06078,
        }
    ]
    assert store.tables["request_db"].rows == [
        request(
            RAWNET3,
            reviewed=True,
            date_review=NOW,
            commit_version=rawnet3().sha,
            valid_repo=True,
            need_review=False,
        )
    ]
    assert store.writes == ["vox1_o_db", "request_db"]


def test_second_run_changes_nothing():
    store = make_store(request(RAWNET3), request(RAWNET3))  # requested twice
    hub = FakeHub({RAWNET3: rawnet3()})
    run(store, hub)
    tables = copy.deepcopy(store.tables)
    store.writes.clear()
    report = run(store, hub)
    assert store.writes == []
    assert report.changes == []
    assert store.tables == tables
    assert len(store.tables["vox1_o_db"].rows) == 1


def test_failure_on_one_model_does_not_stop_the_others():
    store = make_store(request("someone/flaky"), request(RAWNET3))
    hub = FakeHub({"someone/flaky": ConnectionError("timed out"), RAWNET3: rawnet3()})
    report = run(store, hub)
    assert [r["model_id"] for r in store.tables["vox1_o_db"].rows] == [RAWNET3]
    assert report.errors == ["someone/flaky: ConnectionError: timed out"]
    flaky = store.tables["request_db"].rows[0]
    assert flaky == request("someone/flaky")  # left for the next run


def test_dry_run_writes_nothing(capsys):
    store = make_store(request(RAWNET3))
    before = copy.deepcopy(store.tables)
    report = run(store, FakeHub({RAWNET3: rawnet3()}), dry_run=True)
    assert store.writes == []
    assert store.tables == before
    out = capsys.readouterr().out
    assert "[dry run]" in out and "add row in vox1_o_db" in out
    assert report.written == []


def test_new_commit_replaces_the_row():
    store = make_store(request(RAWNET3))
    run(store, FakeHub({RAWNET3: rawnet3()}))
    text = (DATA / "voxcelebs12_rawnet3_espnet3.metrics.json").read_text()
    newer = rawnet3(sha="a" * 40, text=text.replace("0.755", "0.700"))
    report = run(store, FakeHub({RAWNET3: newer}))
    rows = store.tables["vox1_o_db"].rows
    assert len(rows) == 1 and rows[0]["vox1_o:EER"] == 0.7
    assert store.tables["request_db"].rows[0]["commit_version"] == "a" * 40
    assert any("replace row" in line for line in report.changes)


# --------------------------------------------------------------------------- #
# Models that cannot be listed
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "files, reason",
    [
        (ModelFiles("b" * 40, {"system": "esp2_spk"}, None), "no metrics.json"),
        (ModelFiles("b" * 40, {"system": "esp2_spk"}, ""), "empty"),
        (ModelFiles("b" * 40, {"system": None}, rawnet3().metrics_text), "no system"),
    ],
)
def test_unlistable_model_is_marked_for_review(files, reason):
    store = make_store(request("someone/model"))
    report = run(store, FakeHub({"someone/model": files}))
    assert store.tables["vox1_o_db"].rows == []
    assert store.tables["request_db"].rows == [
        request(
            "someone/model",
            reviewed=True,
            date_review=NOW,
            commit_version="b" * 40,
            valid_repo=False,
            need_review=True,
        )
    ]
    assert reason in report.changes[0]
    store.writes.clear()
    run(store, FakeHub({"someone/model": files}))
    assert store.writes == []  # not rejected again at the same commit


@pytest.mark.parametrize(
    "incomplete",
    [
        SubtaskMap({}, []),
        SubtaskMap({"esp2_asr": "asr"}, SUBTASKS.subtasks),
        SubtaskMap({"esp2_spk": "spk"}, []),
    ],
)
def test_request_survives_an_incomplete_map(incomplete):
    store = make_store(request(RAWNET3))
    hub = FakeHub({RAWNET3: rawnet3()})
    report = process_requests(
        "a/b", subtask_map=incomplete, store=store, fetch=hub, now=NOW
    )
    assert len(report.unrouted) == 1 and report.changes == []
    assert store.writes == []
    assert store.tables["request_db"].rows == [request(RAWNET3)]

    run(store, hub)  # the map is fixed; the model's commit is the same

    assert [r["model_id"] for r in store.tables["vox1_o_db"].rows] == [RAWNET3]
    assert store.tables["request_db"].rows[0]["valid_repo"]


def test_request_survives_a_table_without_its_columns(capsys):
    store = make_store(request(RAWNET3))
    store.tables["vox1_o_db"] = Table([], {"model_id": "string", "wer": "double"})
    report = run(store, FakeHub({RAWNET3: rawnet3()}), dry_run=True)
    assert "none of the columns" in report.unrouted[0]
    assert "request left open" in capsys.readouterr().out


def test_missing_repository_is_rejected_once():
    store = make_store(request("someone/gone"))
    report = run(store, FakeHub({}))
    row = store.tables["request_db"].rows[0]
    assert (row["reviewed"], row["valid_repo"], row["need_review"]) == (
        True,
        False,
        True,
    )
    assert "does not exist" in report.changes[0]
    store.writes.clear()
    run(store, FakeHub({}))
    assert store.writes == []


def test_missing_repository_is_listed_once_it_exists():
    store = make_store(request(RAWNET3))
    run(store, FakeHub({}))
    assert store.tables["request_db"].rows[0]["commit_version"] == UNAVAILABLE

    run(store, FakeHub({RAWNET3: rawnet3()}))

    row = store.tables["request_db"].rows[0]
    assert (row["valid_repo"], row["commit_version"]) == (True, rawnet3().sha)
    assert [r["model_id"] for r in store.tables["vox1_o_db"].rows] == [RAWNET3]


def test_hand_review_survives_a_second_request_for_the_same_model():
    by_hand = request(
        RAWNET3,
        reviewed=True,
        date_review="by hand",
        valid_repo=False,
        need_review=False,
    )
    store = make_store(by_hand, request(RAWNET3))

    run(store, FakeHub({RAWNET3: rawnet3()}))

    kept, reviewed = store.tables["request_db"].rows
    assert kept == by_hand
    assert reviewed["commit_version"] == rawnet3().sha


def test_train_files_use_the_declared_train_paths():
    card = {
        "configs": [
            {
                "config_name": "vox",
                "data_files": [
                    {"split": "train", "path": "data/vox-*.parquet"},
                    {"split": "test", "path": "data/vox-test.parquet"},
                ],
            }
        ]
    }
    files = ["data/vox-0.parquet", "vox/train-0.parquet", "README.md"]
    assert train_files("vox", files, card) == ["data/vox-0.parquet"]


def test_train_files_fallback_skips_other_splits():
    files = ["vox/train-00000-of-00001.parquet", "vox/test-00000-of-00001.parquet"]
    assert train_files("vox", files, {}) == ["vox/train-00000-of-00001.parquet"]


def test_bsrnn_without_system_is_not_listed():
    files = ModelFiles(
        "c82bcae32f9586b914982fbe9f2a665b6c87d660",
        {"system": None},
        (DATA / "urgent25_snoar_supervised_commercial_bsrnn.metrics.json").read_text(),
    )
    store = make_store(request(BSRNN))
    report = run(store, FakeHub({BSRNN: files}))
    assert store.tables["vox1_o_db"].rows == []
    assert "names no system" in report.changes[0]


def test_missing_subtask_table_is_left_for_the_next_run():
    store = make_store(request(RAWNET3))
    del store.tables["vox1_o_db"]
    report = run(store, FakeHub({RAWNET3: rawnet3()}))
    assert "LookupError" in report.errors[0]
    assert store.writes == []


# --------------------------------------------------------------------------- #
# Requests the Space adds while the job runs
# --------------------------------------------------------------------------- #
class RacingStore(FakeStore):
    """The Space appends a request between the job's two reads of request_db."""

    def read_table(self, config):
        if config == "request_db":
            self.request_reads = getattr(self, "request_reads", 0) + 1
            if self.request_reads == 2:
                self.tables["request_db"].rows.append(request("someone/new"))
        return super().read_table(config)


def test_request_added_during_the_run_is_kept():
    store = RacingStore(make_store(request(RAWNET3)).tables)
    run(store, FakeHub({RAWNET3: rawnet3()}))
    rows = store.tables["request_db"].rows
    assert [r["model_id"] for r in rows] == [RAWNET3, "someone/new"]
    assert rows[0]["reviewed"] and rows[1] == request("someone/new")


class ConcurrentHub:
    """A dataset where a submission lands just before our first commits."""

    def __init__(self, monkeypatch, submissions):
        import huggingface_hub

        self.pa = pytest.importorskip("pyarrow")
        self.pq = pytest.importorskip("pyarrow.parquet")
        schema = {"string": self.pa.string(), "bool": self.pa.bool_()}
        self.schema = self.pa.schema([(k, schema[t]) for k, t in REQUEST_TYPES.items()])
        self.rows, self.revision = [request(RAWNET3)], 0
        self.submissions = submissions
        monkeypatch.setattr(HubStore, "_read_shards", lambda store, config: self.read())
        monkeypatch.setattr(huggingface_hub.HfApi, "create_commit", self.commit)

    def read(self):
        table = self.pa.Table.from_pylist(self.rows, schema=self.schema)
        return str(self.revision), {"request_db/train-0.parquet": table}

    def commit(self, repo_id, operations, parent_commit, **kwargs):
        from huggingface_hub.errors import HfHubHTTPError

        if self.submissions:
            self.submissions -= 1
            self.revision += 1
            self.rows.append(request(f"someone/new{self.revision}"))
        if parent_commit != str(self.revision):
            response = SimpleNamespace(status_code=412, headers={}, request=None)
            raise HfHubHTTPError("precondition failed", response=response)
        (op,) = operations
        new = self.pq.read_table(self.pa.BufferReader(op.path_or_fileobj))
        assert new.schema == self.schema
        self.rows, self.revision = new.to_pylist(), self.revision + 1


def review_rawnet3(table):
    return apply_request_status(table, {RAWNET3: {"reviewed": True}})


def test_submission_during_the_write_is_kept(monkeypatch):
    hub = ConcurrentHub(monkeypatch, submissions=2)
    assert HubStore("a/b").update_table("request_db", review_rawnet3, "review")
    assert hub.rows == [
        request(RAWNET3, reviewed=True),
        request("someone/new1"),
        request("someone/new2"),
    ]
    assert not HubStore("a/b").update_table("request_db", review_rawnet3, "review")


def test_write_gives_up_when_the_dataset_never_settles(monkeypatch):
    hub = ConcurrentHub(monkeypatch, submissions=100)
    with pytest.raises(LeaderboardError, match="run the job again"):
        HubStore("a/b").update_table("request_db", review_rawnet3, "review")
    assert not any(r["reviewed"] for r in hub.rows)


# --------------------------------------------------------------------------- #
# Fitting a row to a table, and the command
# --------------------------------------------------------------------------- #
def test_fit_row_drops_unknown_scores_and_casts():
    table = Table([], {"model_id": "string", "params": "int64", "vox1_o:EER": "double"})
    row = {"model_id": "a/b", "params": "", "url": "u", "vox1_o:EER": 1, "vox1_o:x": 2}
    fitted, left_out = fit_row(row, table)
    assert fitted == {"model_id": "a/b", "params": None, "vox1_o:EER": 1.0}
    assert left_out == ["vox1_o:x"]


def test_fit_row_without_a_shared_score_column():
    table = Table([], {"model_id": "string", "vox1_e:EER": "double"})
    with pytest.raises(LeaderboardError, match="none of the columns"):
        fit_row({"model_id": "a/b", "vox1_o:EER": 1.0}, table)


def test_shipped_subtask_map_points_vox1_o_at_the_voxceleb_table():
    m = load_subtask_map()
    assert m.tasks["esp2_spk"] == "spk"
    [entry] = [e for e in m.subtasks if e["test_set"] == "vox1_o"]
    assert (entry["task"], entry["subtask_id"]) == ("spk", "voxceleb_spk1")
    assert entry["columns"] == {"vox1_o:EER": "eer", "vox1_o:minDCF": "mindcf"}


def write_map(tmp_path, subtasks, tasks="tasks:\n  esp2_spk: spk\n"):
    path = tmp_path / "map.yaml"
    path.write_text(tasks + "subtasks:\n" + subtasks)
    return str(path)


def test_subtask_map_columns_must_be_a_mapping(tmp_path):
    path = write_map(
        tmp_path,
        "  - task: spk\n    test_set: vox1_o\n    subtask_id: x\n    columns: [eer]\n",
    )
    with pytest.raises(ValueError, match="mapping"):
        load_subtask_map(path)


def test_subtask_map_entry_without_a_key(tmp_path):
    path = write_map(tmp_path, "  - task: spk\n    test_set: vox1_o\n")
    with pytest.raises(ValueError, match="subtask_id"):
        load_subtask_map(path)


def test_subtask_map_refuses_a_task_no_system_belongs_to(tmp_path):
    path = write_map(
        tmp_path, "  - task: tts\n    test_set: vctk\n    subtask_id: vctk_tts\n"
    )
    with pytest.raises(ValueError, match="no system is assigned"):
        load_subtask_map(path)


ENTRY = "  - {task: spk, test_set: %s, subtask_id: %s, columns: {%s}}\n"


@pytest.mark.parametrize(
    "subtasks, reason",
    [
        (ENTRY % ("vox1_o", "a", "") + ENTRY % ("vox1_o", "b", ""), "listed twice"),
        (
            ENTRY % ("vox1_o", "a", "'vox1_o:EER': eer")
            + ENTRY % ("vox1_e", "a", "'vox1_e:EER': eer"),
            "renames both",
        ),
        ("  []\n", "at least one"),
    ],
)
def test_subtask_map_refuses_ambiguous_or_empty_maps(tmp_path, subtasks, reason):
    with pytest.raises(ValueError, match=reason):
        load_subtask_map(write_map(tmp_path, subtasks))


def test_rename_never_overwrites_a_score():
    m = SubtaskMap(
        SUBTASKS.tasks, [dict(SUBTASKS.subtasks[0], columns={"vox1_o:EER": "url"})]
    )
    with pytest.raises(LeaderboardError, match="two values for column 'url'"):
        rename_columns({"url": "u", "vox1_o:EER": 0.7}, "vox1_o", m)


def test_two_systems_of_one_task_share_its_table():
    shared = SubtaskMap(
        {"esp2_spk": "spk", "other_spk": "spk"},
        [{"task": "spk", "test_set": "vox1_o", "subtask_id": "vox1_o", "columns": {}}],
    )
    other = "someone/other_spk_model"
    files = rawnet3(sha="c" * 40)
    files.meta = {"system": "other_spk"}
    store = make_store(request(RAWNET3), request(other))

    process_requests(
        "me/leaderboard_test",
        subtask_map=shared,
        store=store,
        fetch=FakeHub({RAWNET3: rawnet3(), other: files}),
        now=NOW,
    )

    rows = store.tables["vox1_o_db"].rows
    assert {(r["model_id"], r["system"]) for r in rows} == {
        (RAWNET3, "esp2_spk"),
        (other, "other_spk"),
    }


@pytest.mark.parametrize(
    "text",
    [
        "- [a, list, not, a, mapping]\n",
        "tasks: [esp2_spk]\nsubtasks: []\n",
        "tasks: {esp2_spk: spk}\nsubtasks: {task: spk}\n",
        "tasks: {esp2_spk: spk}\nsubtasks:\n  - [not, a, mapping]\n",
        "- {unclosed\n",
    ],
)
def test_command_reports_a_bad_subtask_map_without_a_traceback(tmp_path, capsys, text):
    import argparse

    path = tmp_path / "map.yaml"
    path.write_text(text)
    args = argparse.Namespace(
        dataset="a/b", dry_run=True, subtasks=str(path), model=None
    )

    assert _run_update(args) == 2
    assert "cannot read the subtask map" in capsys.readouterr().out


def test_command_reports_a_missing_subtask_map(tmp_path, capsys):
    import argparse

    args = argparse.Namespace(
        dataset="a/b", dry_run=True, subtasks=str(tmp_path / "none.yaml"), model=None
    )

    assert _run_update(args) == 2
    assert "none.yaml" in capsys.readouterr().out


@pytest.mark.parametrize("status", [401, 403, 500, None])
def test_command_reports_dataset_write_access(status, monkeypatch, capsys):
    from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

    datasets = pytest.importorskip("datasets")
    store = make_store(request(RAWNET3))
    store.tables["voxceleb_spk1_db"] = store.tables["vox1_o_db"]
    store.tables["voxceleb_spk1_db"].types.update({"eer": "double", "mindcf": "double"})
    monkeypatch.setattr(HubStore, "read_table", lambda self, c: store.read_table(c))
    monkeypatch.setattr(HubModelFetcher, "__call__", lambda self, model: rawnet3())

    def denied(dataset, *args, **kwargs):
        if status is None:
            raise LocalTokenNotFoundError("internal error details")
        response = SimpleNamespace(status_code=status, headers={}, request=None)
        raise HfHubHTTPError("internal error details", response=response)

    monkeypatch.setattr(datasets.Dataset, "push_to_hub", denied)
    command = ["leaderboard", "update", "--dataset", "espnet/leaderboard_results"]
    if status == 500:
        with pytest.raises(HfHubHTTPError):
            main(command)
        return

    assert main(command) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Cannot write 'voxceleb_spk1_db'" in captured.err
    assert "espnet/leaderboard_results" in captured.err
    assert (f"HTTP {status}" if status else "no token found") in captured.err
    assert "HF_TOKEN" in captured.err and "hf auth login" in captured.err
    assert "write access" in captured.err and "--dry-run" in captured.err
    assert "internal error details" not in captured.err


def test_command_reports_dataset_read_access(monkeypatch, capsys):
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    pytest.importorskip("pyarrow")

    def denied(*args, **kwargs):
        response = SimpleNamespace(status_code=401, headers={}, request=None)
        raise HfHubHTTPError("internal error details", response=response)

    monkeypatch.setattr(HfApi, "dataset_info", denied)
    assert main(["leaderboard", "update", "--dataset", "a/b", "--dry-run"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Cannot read 'request_db' in Hugging Face dataset 'a/b'" in captured.err
    assert "read access" in captured.err
    assert "--dry-run" not in captured.err


def test_backfill_reads_public_model_metadata_and_updates_only_missing_counts(
    monkeypatch, tmp_path, capsys
):
    import huggingface_hub

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    types = {"model_id": "string", "params": "int64", "url": "bool", "eer": "double"}
    paper, unreported = "author/paper", "someone/unreported"
    rows = [
        {"model_id": RAWNET3, "params": 0, "url": True, "eer": 0.7},
        {"model_id": paper, "params": None, "url": False, "eer": 0.8},
        {"model_id": unreported, "params": None, "url": True, "eer": 0.9},
    ]
    # Another writer filled a count after the job read the table.
    latest_rows = rows + [{"model_id": RAWNET3, "params": 30, "url": True, "eer": 1.0}]
    latest = pa.Table.from_pylist(latest_rows)
    fetched, downloaded, commits = [], [], []
    readme = tmp_path / "README.md"
    readme.write_text("No count in card")

    def model_info(api, model_id):
        assert api.token is False
        fetched.append(model_id)
        totals = {RAWNET3: {"total": 28_532_866}, unreported: None}
        return SimpleNamespace(
            sha="model-sha", private=False, safetensors=totals[model_id]
        )

    def download(model_id, path, revision, token):
        from huggingface_hub.errors import EntryNotFoundError

        assert revision == "model-sha" and token is False
        downloaded.append(path)
        if path == "README.md":
            return readme
        raise EntryNotFoundError("No model metadata file")

    def create_commit(api, repo_id, **kwargs):
        assert repo_id == "a/b" and kwargs["parent_commit"] == "fresh-sha"
        (op,) = kwargs["operations"]
        assert op.path_in_repo == "table.parquet"
        commits.append(pq.read_table(pa.BufferReader(op.path_or_fileobj)))

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", model_info)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub.HfApi, "create_commit", create_commit)
    monkeypatch.setattr(HubStore, "read_table", lambda self, config: Table(rows, types))
    monkeypatch.setattr(
        HubStore,
        "_read_shards",
        lambda self, config: ("fresh-sha", {"table.parquet": latest}),
    )

    command = [
        "leaderboard",
        "backfill-params",
        "--dataset",
        "a/b",
        "--subtask",
        "vox1_o",
    ]
    assert main([*command, "--dry-run"]) == 0
    assert "29M parameters" in capsys.readouterr().out
    assert commits == []
    assert main(command) == 0
    assert fetched == [RAWNET3, unreported] * 2
    assert set(downloaded) == {"README.md", "meta.yaml"}
    (result,) = commits
    assert result["params"].to_pylist() == [29, None, None, 30]
    assert result.drop(["params"]).equals(latest.drop(["params"]))


def test_command_has_no_token_option():
    import argparse

    parser = argparse.ArgumentParser(prog="espnet3")
    add_arguments(parser.add_subparsers(dest="command"))
    with pytest.raises(SystemExit):
        parser.parse_args(["leaderboard", "update", "--dataset", "a/b", "--token", "x"])


# --------------------------------------------------------------------------- #
# A store shaped like espnet/leaderboard_results
# --------------------------------------------------------------------------- #
PROD_MAP = SubtaskMap(
    {"esp2_spk": "spk"},
    [
        {
            "task": "spk",
            "test_set": "vox1_o",
            "subtask_id": "voxceleb_spk1",
            "columns": {"vox1_o:EER": "eer", "vox1_o:minDCF": "mindcf"},
        }
    ],
)
PROD_VOX = [  # espnet/leaderboard_results, voxceleb_spk1_db, 2026-12-08
    ("espnet/voxcelebs12_ecapa_wavlm_joint", 0.394, 0.0379),
    ("espnet/voxcelebs12_ska_wavlm_joint", 0.516, 0.0429),
    ("espnet/voxcelebs12_ska_wavlm_frozen", 0.564, 0.0548),
    ("espnet/voxcelebs12_ecapa_frozen", 0.638, 0.0499),
    ("espnet/voxcelebs12_ska_mel", 0.729, 0.0457),
    ("espnet/voxcelebs12_rawnet3", 0.739, 0.0581),
    ("espnet/voxcelebs12_mfaconformer_mel", 0.782, 0.0656),
    ("espnet/voxcelebs12_ecapa_mel", 0.856, 0.0666),
    ("espnet/voxcelebs12_xvector_mel", 1.81, 0.1251),
]


def make_prod_store(*requests):
    prod_request_types = dict(REQUEST_TYPES, sub_task_id="string")
    return FakeStore(
        {
            "request_db": Table(
                [dict(r, sub_task_id=None) for r in requests], prod_request_types
            ),
            "sub_task_db": Table(
                [
                    {
                        "task_id": "spk",
                        "sub_task_id": "voxceleb_spk1",
                        "metrics": [":eer:min", ":mindcf:max"],
                    }
                ],
                {"task_id": "string", "sub_task_id": "string", "metrics": "list"},
            ),
            "voxceleb_spk1_db": Table(
                [
                    {"model_id": m, "url": True, "params": 0, "eer": e, "mindcf": d}
                    for m, e, d in PROD_VOX
                ],
                {
                    "model_id": "string",
                    "url": "bool",
                    "params": "int64",
                    "eer": "double",
                    "mindcf": "double",
                },
            ),
        }
    )


def run_prod(store, hub, model_ids=None):
    return process_requests(
        "espnet/leaderboard_results",
        subtask_map=PROD_MAP,
        model_ids=model_ids,
        store=store,
        fetch=hub,
        now=NOW,
    )


HAND_REVIEWED = request(
    "espnet/voxcelebs12_rawnet3", reviewed=True, date_review="now", need_review=False
)


def test_rawnet3_goes_in_at_its_rank_with_the_table_columns():
    store = make_prod_store(HAND_REVIEWED, request(RAWNET3))
    report = run_prod(store, FakeHub({RAWNET3: rawnet3()}))
    rows = store.tables["voxceleb_spk1_db"].rows
    assert [r["model_id"] for r in rows] == [m for m, _, _ in PROD_VOX[:6]] + [
        RAWNET3
    ] + [m for m, _, _ in PROD_VOX[6:]]
    assert rows[6] == {
        "model_id": RAWNET3,
        "url": True,
        "params": 29,
        "eer": 0.755,
        "mindcf": 0.06078,
    }
    assert "rank 7 of 10" in report.changes[0]
    assert "the table has no system column" in report.changes[0]


def test_ranks_are_those_of_the_final_table(capsys):
    """Each model is added above the one before it."""
    store = make_prod_store(*(request(f"someone/m{i}") for i in range(3)))
    text = '{"x.EER": {"vox1_o": {"EER": %s}}}'
    hub = FakeHub(
        {
            f"someone/m{i}": rawnet3(sha=str(i) * 40, text=text % eer)
            for i, eer in enumerate([0.3, 0.2, 0.1])
        }
    )
    report = run_prod(store, hub)
    ranks = [line.split("; rank ")[1] for line in report.changes if "; rank " in line]
    assert ranks == ["3 of 12", "2 of 12", "1 of 12"]
    rows = store.tables["voxceleb_spk1_db"].rows
    assert [r["eer"] for r in rows[:4]] == [0.1, 0.2, 0.3, 0.394]


def test_hand_reviewed_requests_are_not_touched_or_fetched():
    store = make_prod_store(HAND_REVIEWED)
    hub = FakeHub({})  # fetching anything would reject it as missing
    report = run_prod(store, hub)
    assert report.changes == [] and store.writes == []


def test_only_the_named_model_is_processed():
    store = make_prod_store(request("someone/other"), request(RAWNET3))
    hub = FakeHub({RAWNET3: rawnet3()})  # someone/other would be rejected
    run_prod(store, hub, model_ids=[RAWNET3])
    other, mine = store.tables["request_db"].rows
    assert other == dict(request("someone/other"), sub_task_id=None)
    assert mine["reviewed"] and mine["commit_version"] == rawnet3().sha


# --------------------------------------------------------------------------- #
# Tables that disagree with sub_task_db
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "metrics, rows, problems",
    [
        (["test:bleu:max"], [{"test:bleu": 3.7}, {"test:bleu": 2.7}], []),
        (
            ["test:bleu:max"],
            [{"test:bleu": 2.7}, {"test:bleu": 3.7}],
            ["t_db: rows are not in the order of test:bleu"],
        ),
        (
            [":mcd:min", ":wer:min"],
            [{"mcd": 7.19, "cer": 8.1}],
            ["t_db: no column wer, which sub_task_db lists"],
        ),
        (
            [":eer:min", ":mindcf:max"],
            [{"eer": 6.0, "mindcf": 0.29}],
            ["sub_task_db: t has mindcf:max, but a lower mindcf is better"],
        ),
        # Equal scores, a missing score and an unknown metric are all fine.
        ([":eer:min"], [{"eer": 1.0}, {"eer": 1.0}, {"eer": None}], []),
        ([":new:max"], [{"new": 2.0}, {"new": 1.0}], []),
        (None, [{"eer": 2.0}, {"eer": 1.0}], []),
    ],
)
def test_check_tables(metrics, rows, problems):
    table = Table(rows, dict.fromkeys(rows[0], "double"))
    subtasks = [{"sub_task_id": "t", "metrics": metrics}]
    assert check_tables(subtasks, {"t_db": table}.__getitem__) == problems


def test_check_tables_skips_a_subtask_without_a_table():
    subtasks = [{"sub_task_id": "t", "metrics": [":eer:min"]}]
    assert check_tables(subtasks, {}.__getitem__) == []


@pytest.mark.parametrize("dry_run", [True, False])
def test_job_warns_about_the_dataset_and_leaves_it_alone(dry_run, capsys, caplog):
    store = make_prod_store()  # its mindcf is ranked by max
    before = copy.deepcopy(store.tables)
    report = process_requests(
        "a/b", dry_run=dry_run, subtask_map=PROD_MAP, store=store, fetch=FakeHub({})
    )
    assert len(report.warnings) == 1 and "mindcf:max" in report.warnings[0]
    assert report.errors == []  # the exit code stays 0
    assert report.warnings[0] in capsys.readouterr().out + caplog.text
    assert store.writes == [] and store.tables == before


def test_check_sees_the_tables_the_run_leaves_behind():
    """A table the run sorts again is not reported, in a dry run either."""
    store = make_prod_store(request(RAWNET3))
    store.tables["voxceleb_spk1_db"].rows.reverse()
    report = process_requests(
        "a/b",
        dry_run=True,
        subtask_map=PROD_MAP,
        store=store,
        fetch=FakeHub({RAWNET3: rawnet3()}),
    )
    assert not any("order" in line for line in report.warnings)
