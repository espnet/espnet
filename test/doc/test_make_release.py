"""The rule that decides what a release is called.

It is load-bearing: the milestone title becomes version.txt, version.txt is
what PyPI publishes, and the tag is `v.` plus the same string. A title the
rule lets through and PyPI will not accept is a release that dies at the
upload, which is how the 202604 series went out wrong.
"""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

SCRIPT = Path(__file__).parents[2] / "doc" / "make_release.py"


def _module():
    # doc/ is not a package, and the script imports github at module level.
    # PyGithub is not an espnet dependency, so CI does not have it. None of
    # the functions tested here talk to GitHub, so an empty stand-in lets the
    # script load; skipping instead would leave every test here silently
    # unrun. Anything that does reach for GitHub fails with AttributeError.
    try:
        import github  # noqa: F401
    except ImportError:
        stub = {"github": types.ModuleType("github")}
    else:
        stub = {}
    spec = importlib.util.spec_from_file_location("make_release", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stub):
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "title, version",
    [
        ("v.202610", "202610"),
        ("v.202610.post1", "202610.post1"),
        ("v.202610.post12", "202610.post12"),
        ("202610", "202610"),  # the prefix is optional
    ],
)
def test_a_release_milestone_names_its_version(title, version):
    assert _module().release_version(title) == version


@pytest.mark.parametrize(
    "title",
    [
        # PyPI will not take this one, and version.txt is what it publishes
        "v.202610-patch1",
        "v.202610patch1",
        "v.2026101",
        "v.20261",
        "v.202610.post",
        "v.202610.dev1",
        # \d would take these; PyPI would not
        "v.２０２６１０",
        "v.202610.post１",
        "Backlog",
        "",
    ],
)
def test_anything_pypi_would_refuse_is_not_a_release(title):
    assert _module().release_version(title) is None


def _pin_files(module, tmp_path, monkeypatch, dockerfile, readme):
    (tmp_path / "Dockerfile").write_text(dockerfile)
    (tmp_path / "README.md").write_text(readme)
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        module,
        "VERSION_PINS",
        [(tmp_path / "Dockerfile", pattern) for _, pattern in module.VERSION_PINS[:1]]
        + [(tmp_path / "README.md", pattern) for _, pattern in module.VERSION_PINS[1:]],
    )


def test_apply_writes_the_release_into_the_docker_pins(tmp_path, monkeypatch):
    module = _module()
    _pin_files(
        module,
        tmp_path,
        monkeypatch,
        "FROM x\nARG ESPNET_VERSION=202610\nRUN pip install espnet\n",
        "docker build --build-arg ESPNET_VERSION=202610 -t espnet-inference .\n",
    )
    assert module.pins_up_to_date("202611", will_apply=False)
    # --apply is what writes them, so their being stale is not a problem there
    assert module.pins_up_to_date("202611", will_apply=True) == []

    module.update_pins("202611")

    assert (tmp_path / "Dockerfile").read_text() == (
        "FROM x\nARG ESPNET_VERSION=202611\nRUN pip install espnet\n"
    )
    assert (
        "--build-arg ESPNET_VERSION=202611 -t" in (tmp_path / "README.md").read_text()
    )
    assert module.pins_up_to_date("202611", will_apply=False) == []


def test_a_pin_the_pattern_no_longer_finds_fails_even_under_apply(
    tmp_path, monkeypatch
):
    module = _module()
    _pin_files(module, tmp_path, monkeypatch, "FROM x\n", "nothing here\n")
    assert len(module.pins_up_to_date("202611", will_apply=True)) == 2


def test_the_docker_pins_name_the_release_in_version_txt():
    module = _module()
    version = module.VERSION_FILE.read_text().strip()
    for path, versions in module.pinned_versions():
        assert versions, f"{path}: VERSION_PINS finds nothing"
        assert set(versions) == {version}, f"{path} says {versions}, not {version}"


def _tags(*names):
    # what repo.get_tags() yields
    return [SimpleNamespace(name=name) for name in names]


# The order GitHub lists these tags in: a release comes before its own
# patches. The list is abridged, and untagged-<hash> stands where the tag a
# published untagged draft left behind would be.
GITHUB_TAG_ORDER = [
    "v.202611",
    "v.202610",
    "v.202610.post2",
    "v.202610.post1",
    "untagged-0cfd089fdcf6777f43a3",
    "v.202609",
    "v.202609-patch3",
    "v.202609-patch2",
    "v.202609-patch1",
    "v.202604",
    "v.202604-patch1",
    "v.202402",
    "v.0.10.6",
]


@pytest.mark.parametrize(
    "version, previous",
    [
        # GitHub lists v.202610 first; the release before 202611 is post2
        ("202611", "v.202610.post2"),
        ("202610.post2", "v.202610.post1"),
        ("202610.post1", "v.202610"),
        # -patchN is the old spelling of .postN
        ("202610", "v.202609-patch3"),
        ("202609.post3", "v.202609-patch2"),
        ("202609.post1", "v.202609"),
        ("202605", "v.202604-patch1"),
        ("202402", "v.0.10.6"),
        # a release cut after the newest tag
        ("202612", "v.202611"),
    ],
)
def test_the_previous_release_is_the_highest_version_below(version, previous):
    found = _module().previous_release(_tags(*GITHUB_TAG_ORDER), version)
    assert found.name == previous


@pytest.mark.parametrize(
    "name",
    [
        "untagged-0cfd089fdcf6777f43a3",
        "latest",
        "v.202611rc1",
        "v.202611.dev1",
        # PEP 440 parses these, but no ESPnet release is spelled this way
        "v.202610.1",
        "v202611",
        "202611",
        "v.0.3.0-beta",
    ],
)
def test_a_tag_that_names_no_release_is_never_the_previous_one(name):
    module = _module()
    assert module.tag_version(name) is None
    assert module.previous_release(_tags(name), "202611") is None


def test_a_non_release_tag_does_not_outrank_a_post_release():
    tags = _tags("v.202610.1", *GITHUB_TAG_ORDER)
    assert _module().previous_release(tags, "202611").name == "v.202610.post2"


def test_the_first_release_has_no_previous_one():
    assert _module().previous_release(_tags("v.202611"), "202611") is None


class _FakeRelease:
    def __init__(
        self, repo, id, tag_name, name, draft, target_commitish="master", body=None
    ):
        self.repo = repo
        self.id = id
        self.tag_name = tag_name
        # PyGithub's GitRelease has the title as .name; .title is deprecated
        self.name = name
        self.body = body
        self.draft = draft
        self.target_commitish = target_commitish
        self.html_url = f"https://github.test/releases/{id}"

    def update_release(self, name, message, draft=False, prerelease=False, **kw):
        self.repo.calls.append(("update", dict(kw, name=name, draft=draft)))
        self.name = name
        self.body = message
        self.draft = draft
        self.tag_name = kw.get("tag_name", self.tag_name)
        self.target_commitish = kw.get("target_commitish", self.target_commitish)


class _FakeRepo:
    """Enough of a PyGithub Repository for apply_changes.

    `lose_tag` makes the read-back report untagged-<hash>, which is what
    GitHub did with the v.202611 draft. `lose_target` makes it report the
    draft targeting master instead of the pinned commit.
    """

    def __init__(self, releases=(), lose_tag=False, lose_target=False):
        self.releases = []
        self.calls = []
        self.lose_tag = lose_tag
        self.lose_target = lose_target
        for tag_name, title, draft in releases:
            self._add(tag_name, title, draft)

    def _add(self, tag_name, title, draft, target_commitish="master", body=None):
        release = _FakeRelease(
            self, len(self.releases) + 1, tag_name, title, draft, target_commitish, body
        )
        self.releases.append(release)
        return release

    def get_releases(self):
        return list(self.releases)

    def create_git_release(self, tag, name, message, draft=False, **kw):
        self.calls.append(("create", dict(kw, tag=tag, name=name, draft=draft)))
        return self._add(tag, name, draft, body=message, **kw)

    def get_release(self, id):
        release = next(r for r in self.releases if r.id == id)
        if self.lose_tag:
            release.tag_name = "untagged-1c1dd7a6e62a636f0b25"
        if self.lose_target:
            release.target_commitish = "master"
        return release


SHA = "92d65c5a4866c06007c0f36216b592859407e5eb"


def _apply_changes(
    module, tmp_path, monkeypatch, repo, sha=SHA, release_commit=None, notes="notes"
):
    """apply_changes's (release, pinned), with version.txt at the release."""
    version_file = tmp_path / "version.txt"
    version_file.write_text("202611\n")
    monkeypatch.setattr(module, "VERSION_FILE", version_file)
    monkeypatch.setattr(module, "update_readme", lambda version: None)
    monkeypatch.setattr(module, "update_pins", lambda version: None)
    monkeypatch.setattr(
        module, "release_commit", release_commit or (lambda version: sha)
    )
    return module.apply_changes(repo, None, "202611", notes)


def _apply(module, tmp_path, monkeypatch, repo, sha=SHA, release_commit=None):
    """The release apply_changes returns."""
    return _apply_changes(module, tmp_path, monkeypatch, repo, sha, release_commit)[0]


def test_a_new_draft_names_its_tag_and_the_release_commit(tmp_path, monkeypatch):
    module = _module()
    repo = _FakeRepo()
    release = _apply(module, tmp_path, monkeypatch, repo)
    ((call, args),) = repo.calls
    assert call == "create"
    assert args["tag"] == "v.202611"
    assert args["target_commitish"] == SHA
    assert args["draft"] is True
    assert (release.tag_name, release.target_commitish) == ("v.202611", SHA)


def test_a_draft_that_lost_its_tag_is_updated_and_given_it_back(tmp_path, monkeypatch):
    module = _module()
    repo = _FakeRepo([("untagged-1c1dd7a6e62a636f0b25", "ESPnet version 202611", True)])
    release = _apply(module, tmp_path, monkeypatch, repo)
    ((call, args),) = repo.calls
    # not a second draft beside the first
    assert call == "update"
    assert len(repo.releases) == 1
    assert args["tag_name"] == "v.202611"
    assert args["target_commitish"] == SHA
    assert release.tag_name == "v.202611"


def test_a_release_that_reads_back_untagged_stops_the_script(tmp_path, monkeypatch):
    module = _module()
    repo = _FakeRepo(lose_tag=True)
    with pytest.raises(SystemExit, match="untagged-1c1dd7a6e62a636f0b25"):
        _apply(module, tmp_path, monkeypatch, repo)


def test_a_draft_is_not_pinned_before_the_release_commit_exists(tmp_path, monkeypatch):
    module = _module()
    repo = _FakeRepo()
    _apply(module, tmp_path, monkeypatch, repo, sha=None)
    ((_, args),) = repo.calls
    assert "target_commitish" not in args


def test_a_published_release_keeps_its_tag(tmp_path, monkeypatch):
    module = _module()
    repo = _FakeRepo([("v.202611", "ESPnet version 202611", False)])
    _apply(module, tmp_path, monkeypatch, repo)
    ((call, args),) = repo.calls
    assert call == "update"
    assert "tag_name" not in args and "target_commitish" not in args


def test_a_published_release_is_not_checked_against_origin(tmp_path, monkeypatch):
    module = _module()
    repo = _FakeRepo([("v.202611", "ESPnet version 202611", False)])

    def behind_origin(version):
        sys.exit("HEAD is not master on origin")

    _apply(module, tmp_path, monkeypatch, repo, release_commit=behind_origin)
    ((call, args),) = repo.calls
    assert call == "update"
    assert "target_commitish" not in args


def test_a_draft_that_reads_back_unpinned_stops_the_script(tmp_path, monkeypatch):
    module = _module()
    repo = _FakeRepo(lose_target=True)
    with pytest.raises(SystemExit, match="targets 'master'"):
        _apply(module, tmp_path, monkeypatch, repo)


def test_the_exact_tag_wins_over_a_draft_with_the_same_title():
    module = _module()
    # GitHub lists drafts first, so the stray draft comes before the release
    repo = _FakeRepo(
        [
            ("untagged-1c1dd7a6e62a636f0b25", "ESPnet version 202611", True),
            ("v.202611", "ESPnet version 202611", False),
        ]
    )
    found = module.find_release(repo, "v.202611", "ESPnet version 202611")
    assert found.tag_name == "v.202611"


def _git(monkeypatch, module, **answers):
    # sh() stand-in: answers keyed by the git subcommand, None for a failure
    def sh(*args):
        return answers[args[1].replace("-", "_")]

    monkeypatch.setattr(module, "sh", sh)


def test_the_release_commit_is_head_once_it_is_master_on_origin(monkeypatch):
    module = _module()
    _git(
        monkeypatch,
        module,
        show="202611",
        status="",
        rev_parse=SHA,
        ls_remote=f"{SHA}\trefs/heads/master",
    )
    assert module.release_commit("202611") == SHA


@pytest.mark.parametrize(
    "ls_remote",
    [
        # behind origin, or ahead of it with the bump not pushed
        "0123456789abcdef0123456789abcdef01234567\trefs/heads/master",
        # origin unreachable
        None,
    ],
)
def test_a_release_commit_not_on_origin_stops_the_script(monkeypatch, ls_remote):
    module = _module()
    _git(
        monkeypatch,
        module,
        show="202611",
        status="",
        rev_parse=SHA,
        ls_remote=ls_remote,
    )
    with pytest.raises(SystemExit, match="is not master on origin"):
        module.release_commit("202611")


def test_there_is_no_release_commit_before_the_bump_is_committed(monkeypatch, capsys):
    module = _module()
    _git(monkeypatch, module, rev_parse=SHA, show="202610.post2", status="")
    assert module.release_commit("202611") is None
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "status",
    [
        "M README.md",  # --apply just wrote the What's new entry
        "?? notes.md",  # --output wrote the notes into the checkout
    ],
)
def test_a_working_tree_with_changes_is_not_pinned_and_says_why(
    monkeypatch, capsys, status
):
    module = _module()
    _git(monkeypatch, module, rev_parse=SHA, show="202611", status=status)
    assert module.release_commit("202611") is None
    said = capsys.readouterr().out
    assert "working tree is not clean" in said and status in said


def test_version_txt_is_read_from_the_commit_returned(monkeypatch):
    module = _module()
    calls = []
    answers = {
        "rev-parse": SHA,
        "show": "202611",
        "status": "",
        "ls-remote": f"{SHA}\trefs/heads/master",
    }

    def sh(*args):
        calls.append(args)
        return answers[args[1]]

    monkeypatch.setattr(module, "sh", sh)
    assert module.release_commit("202611") == SHA
    assert ("git", "show", f"{SHA}:version.txt") in calls


def test_an_unpinned_draft_gets_no_step_to_publish_it(tmp_path, monkeypatch):
    """The first --apply, before the bump is merged: do not publish."""
    module = _module()
    repo = _FakeRepo()
    release, pinned = _apply_changes(module, tmp_path, monkeypatch, repo, sha=None)
    assert release.draft and not pinned
    steps = module.remaining_steps("202611", release, pinned)
    assert "Do NOT publish the draft yet" in steps
    assert "re-run\n     --apply" in steps
    assert "Publish the draft" not in steps
    assert "PyPI" not in steps and "4. Check the run" not in steps


def test_a_pinned_draft_gets_the_step_to_publish_it(tmp_path, monkeypatch):
    module = _module()
    repo = _FakeRepo()
    release, pinned = _apply_changes(module, tmp_path, monkeypatch, repo)
    assert pinned
    steps = module.remaining_steps("202611", release, pinned)
    assert f"Publish the draft (tag_name v.202611, target\n     {SHA})" in steps
    assert "Do NOT publish" not in steps and "4. Check the run" in steps


def test_a_published_release_gets_no_step_to_publish_it(tmp_path, monkeypatch):
    module = _module()
    repo = _FakeRepo([("v.202611", "ESPnet version 202611", False)])
    release, pinned = _apply_changes(module, tmp_path, monkeypatch, repo)
    assert not release.draft and not pinned
    steps = module.remaining_steps("202611", release, pinned)
    assert "Nothing to publish" in steps and "Publish the draft" not in steps
    assert "Do NOT publish" not in steps


def test_without_apply_the_steps_say_how_to_publish():
    steps = _module().remaining_steps("202611")
    assert "3. Publish the draft. That creates tag v.202611" in steps
    assert "It cannot be undone" in steps and "6. Create the milestone" in steps


@pytest.mark.parametrize(
    "releases",
    [
        # two stray drafts with the title, none with the tag
        [
            ("untagged-1c1dd7a6e62a636f0b25", "ESPnet version 202611", True),
            ("untagged-9f00aa0b11c22d33e44f", "ESPnet version 202611", True),
        ],
        # two drafts with the tag
        [
            ("v.202611", "ESPnet version 202611", True),
            ("v.202611", "ESPnet version 202611 (copy)", True),
        ],
    ],
)
def test_two_matching_releases_stop_the_script(releases):
    module = _module()
    repo = _FakeRepo(releases)
    with pytest.raises(SystemExit, match="2 releases have") as stop:
        module.find_release(repo, "v.202611", "ESPnet version 202611")
    for release in repo.releases:
        assert release.html_url in str(stop.value)


def test_one_tagged_release_wins_over_two_stray_drafts():
    """Only a tie on the tag stops: the title is not looked at once it matches."""
    module = _module()
    repo = _FakeRepo(
        [
            ("untagged-1c1dd7a6e62a636f0b25", "ESPnet version 202611", True),
            ("untagged-9f00aa0b11c22d33e44f", "ESPnet version 202611", True),
            ("v.202611", "ESPnet version 202611", True),
        ]
    )
    assert module.find_release(repo, "v.202611", "ESPnet version 202611").id == 3


def _notes(module, pulls=()):
    """The notes render() writes for v.202611 with these (number, title) pulls."""
    user = SimpleNamespace(login="someone")
    pulls = [SimpleNamespace(number=n, title=t, user=user) for n, t in pulls]
    grouped = {"Bugfix": pulls} if pulls else {}
    milestone = SimpleNamespace(title="v.202611")
    return module.render(milestone, grouped, ["someone"], pulls, "v.202610.post2")


@pytest.mark.parametrize("newline", ["\n", "\r\n"])  # the browser saves \r\n
@pytest.mark.parametrize("draft", [True, False])
def test_a_written_overview_survives_the_next_apply(
    tmp_path, monkeypatch, newline, draft
):
    """The run that pins the draft comes after the Overview may be written."""
    module = _module()
    first = _notes(module, [(1, "one")])
    assert module.OVERVIEW_PLACEHOLDER in first
    written = first.replace(
        module.OVERVIEW_PLACEHOLDER, "Python 3.9 is dropped.\n\nTwo paragraphs.\n"
    )
    repo = _FakeRepo()
    repo._add(
        "v.202611", "ESPnet version 202611", draft, body=written.replace("\n", newline)
    )

    second = _notes(module, [(1, "one"), (2, "two")])
    release, _ = _apply_changes(module, tmp_path, monkeypatch, repo, notes=second)

    assert "Python 3.9 is dropped.\n\nTwo paragraphs.\n" in release.body
    assert module.OVERVIEW_PLACEHOLDER not in release.body
    # the mechanical part is still the new one
    assert "**PR #2**: two" in release.body
    assert release.body == second.replace(
        module.OVERVIEW_PLACEHOLDER, "Python 3.9 is dropped.\n\nTwo paragraphs.\n"
    )


def test_an_overview_still_the_placeholder_is_replaced_by_the_new_notes(
    tmp_path, monkeypatch
):
    module = _module()
    repo = _FakeRepo()
    repo._add("v.202611", "ESPnet version 202611", True, body=_notes(module))
    second = _notes(module, [(2, "two")])
    release, _ = _apply_changes(module, tmp_path, monkeypatch, repo, notes=second)
    assert release.body == second


def test_notes_with_no_overview_section_are_left_as_they_are(
    tmp_path, monkeypatch, capsys
):
    """A body a person restructured is not something to merge into."""
    module = _module()
    repo = _FakeRepo()
    repo._add("v.202611", "ESPnet version 202611", True, body="Written by hand.\n")
    release, pinned = _apply_changes(
        module, tmp_path, monkeypatch, repo, notes=_notes(module, [(2, "two")])
    )
    assert release.body == "Written by hand.\n"
    assert "left as they are" in capsys.readouterr().out
    # the tag and the commit are still set
    assert (release.tag_name, release.target_commitish, pinned) == (
        "v.202611",
        SHA,
        True,
    )


@pytest.mark.parametrize("body", [None, "", "\n"])
def test_a_release_with_no_notes_gets_the_rendered_ones(tmp_path, monkeypatch, body):
    module = _module()
    repo = _FakeRepo()
    repo._add("untagged-1c1dd7a6e62a636f0b25", "ESPnet version 202611", True, body=body)
    notes = _notes(module, [(2, "two")])
    release, _ = _apply_changes(module, tmp_path, monkeypatch, repo, notes=notes)
    assert release.body == notes
