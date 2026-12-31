"""Offline checks for the rules the workflows enforce before they publish.

Run from the repository root:

    uv run --project licensedb pytest tests

GitHub runs a workflow, but the shell inside one runs anywhere. These take the
steps out of the YAML and run them, so a guard is tested as it is written
rather than as it is described.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"

sys.path.insert(0, str(ROOT / "tests"))

import integration  # noqa: E402


def jobs(workflow: str) -> dict[str, dict]:
    return yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"]


def needs(job: dict) -> list[str]:
    wanted = job.get("needs", [])
    return [wanted] if isinstance(wanted, str) else wanted


def git(repo: Path, *args: str) -> str:
    settings = ("user.name=t", "user.email=t@example.com", "commit.gpgsign=false", "tag.gpgsign=false")
    options = [option for setting in settings for option in ("-c", setting)]
    return subprocess.run(
        ["git", *options, *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def commits(tmp_path: Path) -> dict[str, str]:
    """A clone as actions/checkout leaves it: two commits on master, one off it."""
    git(tmp_path, "init", "-q")
    found = {}
    for name in ("released", "head"):
        git(tmp_path, "commit", "-q", "--allow-empty", "-m", name)
        found[name] = git(tmp_path, "rev-parse", "HEAD")
    git(tmp_path, "update-ref", "refs/remotes/origin/master", "HEAD")
    git(tmp_path, "commit", "-q", "--allow-empty", "-m", "unreviewed")
    return {**found, "unreviewed": git(tmp_path, "rev-parse", "HEAD"), "repo": str(tmp_path)}


def guard_output(job: dict, commits: dict[str, str], **env: str) -> str | None:
    """What the guard's own shell, run the way Actions runs it, passes on. None if it refuses."""
    script = next(s["run"] for s in job["steps"] if "--is-ancestor" in s.get("run", ""))
    output = Path(commits["repo"]) / ".git" / "github-output"
    output.write_text("")
    result = subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=commits["repo"],
        env={"PATH": os.environ["PATH"], "GITHUB_OUTPUT": str(output), **env},
        capture_output=True,
        text=True,
    )
    return output.read_text() if result.returncode == 0 else None


def guard_accepts(job: dict, commits: dict[str, str], **env: str) -> bool:
    return guard_output(job, commits, **env) is not None


@pytest.mark.parametrize(
    "event, ref, commit, published",
    [
        ("push", "refs/heads/master", "head", True),
        # A run that waited in the queue while master moved on.
        ("push", "refs/heads/master", "released", True),
        ("workflow_dispatch", "refs/heads/master", "head", True),
        ("release", "refs/tags/v1", "released", True),
        ("release", "refs/tags/v1", "unreviewed", False),
        ("workflow_dispatch", "refs/heads/feature", "unreviewed", False),
        ("workflow_dispatch", "refs/tags/v1", "unreviewed", False),
        # Reviewed, but an old build must not replace the current rolling one.
        ("workflow_dispatch", "refs/tags/v1", "released", False),
    ],
)
def test_build_publishes_reviewed_commits_only(commits, event, ref, commit, published):
    accepted = guard_accepts(
        jobs("build.yml")["reviewed"],
        commits,
        GITHUB_EVENT_NAME=event,
        GITHUB_REF=ref,
        GITHUB_SHA=commits[commit],
    )
    assert accepted is published


@pytest.mark.parametrize("event, ref, tag, group", [
    ("push", "refs/heads/master", None, "build-rolling"),
    ("workflow_dispatch", "refs/heads/master", None, "build-rolling"),
    ("release", "refs/tags/v1", "v1", "build-v1"),
    ("workflow_dispatch", "refs/heads/feature", None, "build-refs/heads/feature"),
    ("workflow_dispatch", "refs/tags/v1", None, "build-refs/tags/v1"),
])
def test_only_builds_that_publish_to_the_same_release_queue_together(event, ref, tag, group):
    """A run that waits is dropped for a newer one of its group."""
    github = SimpleNamespace(
        event_name=event, ref=ref, event=SimpleNamespace(release=SimpleNamespace(tag_name=tag))
    )
    template = yaml.safe_load((WORKFLOWS / "build.yml").read_text())["concurrency"]["group"]
    prefix, expression = template.removesuffix("}}").split("${{")
    # On strings these two operators mean the same in both languages.
    python = expression.replace("&&", "and").replace("||", "or").strip()
    assert prefix + eval(python, {"github": github}) == group


def test_every_build_job_that_can_publish_waits_for_the_guard():
    for name, job in jobs("build.yml").items():
        if "write" in job.get("permissions", {}).values():
            assert "reviewed" in needs(job), f"{name} can publish without the guard"
            # always() runs a job whatever its needs did, so it has to ask.
            if "always()" in job.get("if", ""):
                assert "needs.reviewed.result == 'success'" in job["if"], name


@pytest.mark.parametrize("workflow, job, variable", [
    ("sboms.yml", "reviewed", "BUILT"),
    ("licensedb.yml", "prepare-matrix", "GITHUB_SHA"),
])
def test_the_other_publishers_accept_reviewed_commits_only(commits, workflow, job, variable):
    guard = jobs(workflow)[job]
    for reviewed in (commits["head"], commits["released"]):
        assert guard_accepts(guard, commits, **{variable: reviewed})
    # The last is a commit the clone does not have, as one from a fork is.
    for refused in (commits["unreviewed"], "", "0" * 40):
        assert not guard_accepts(guard, commits, **{variable: refused})


@pytest.mark.parametrize("workflow, job", [
    ("build.yml", "reviewed"), ("sboms.yml", "reviewed"), ("licensedb.yml", "prepare-matrix")
])
def test_a_tag_cannot_stand_in_for_master(commits, workflow, job):
    """git reads `origin/master` as the tag of that name, if there is one."""
    git(Path(commits["repo"]), "tag", "origin/master", commits["unreviewed"])
    sha = {"GITHUB_SHA": commits["unreviewed"], "BUILT": commits["unreviewed"]}
    assert not guard_accepts(jobs(workflow)[job], commits, GITHUB_EVENT_NAME="release", **sha)


def test_sboms_describe_the_commit_the_guard_looked_at(commits):
    """A release tag is resolved once: a branch may have its name, and both can move."""
    repo, guard = Path(commits["repo"]), jobs("sboms.yml")["reviewed"]
    git(repo, "tag", "-a", "-m", "annotated, so not a commit itself", "v1", commits["released"])
    git(repo, "update-ref", "refs/heads/v1", commits["unreviewed"])
    git(repo, "update-ref", "refs/remotes/origin/v1", commits["unreviewed"])
    git(repo, "tag", "v2", commits["unreviewed"])
    git(repo, "update-ref", "refs/remotes/origin/v3", commits["head"])

    assert guard_output(guard, commits, TAG="v1", BUILT=commits["head"]) == f"sha={commits['released']}\n"
    assert guard_output(guard, commits, BUILT=commits["head"]) == f"sha={commits['head']}\n"
    # A tag on an unreviewed commit, a branch, and nothing at all.
    for tag in ("v2", "v3", "v4"):
        assert not guard_accepts(guard, commits, TAG=tag, BUILT=commits["head"])

    for name in ("sources", "bundles"):
        steps = jobs("sboms.yml")[name]["steps"]
        checkouts = [s for s in steps if s.get("uses", "").startswith("actions/checkout@")]
        assert [s.get("with", {}).get("ref") for s in checkouts] == ["${{ needs.reviewed.outputs.sha }}"], name


@pytest.mark.parametrize("workflow, guard", [("sboms.yml", "reviewed"), ("licensedb.yml", "prepare-matrix")])
def test_every_other_job_that_can_publish_waits_for_its_guard(workflow, guard):
    writers = {n: j for n, j in jobs(workflow).items() if "write" in j.get("permissions", {}).values()}
    assert writers
    for name, job in writers.items():
        assert guard in needs(job), f"{name} can publish without the guard"
        # A status function would run the job although the guard refused.
        assert "always()" not in job.get("if", "") and "cancelled()" not in job.get("if", ""), name


def restores_a_cache(step: dict) -> bool:
    """Whether a step unpacks an Actions cache entry. The setup actions do by default."""
    action, options = step.get("uses", "").split("@")[0], step.get("with", {})
    if action.startswith("actions/cache"):
        return True
    return (action == "actions/setup-go" and options.get("cache") is not False) or (
        action == "astral-sh/setup-uv" and options.get("enable-cache") is not False
    )


@pytest.mark.parametrize("workflow", ["build.yml", "sboms.yml", "licensedb.yml"])
def test_nothing_published_is_built_from_a_restored_cache(workflow):
    restoring = [name for name, job in jobs(workflow).items() if any(map(restores_a_cache, job["steps"]))]
    assert not restoring


def test_cargo_cyclonedx_is_compiled_from_the_repository_lockfile():
    """`cargo install` reads the lockfile inside the crate and never ours."""
    script = "\n".join(s.get("run", "") for s in jobs("build.yml")["build-rust"]["steps"])
    commands = [" ".join(c.split()) for c in script.replace("\\\n", " ").splitlines()]
    cargo = [c for c in commands if c.startswith("cargo ")]
    assert len(cargo) == 1
    assert cargo[0].startswith("cargo build ") and "--locked" in cargo[0].split()


def test_integration_never_reuses_a_bundle_an_earlier_run_left(monkeypatch, tmp_path):
    monkeypatch.setattr(integration, "CACHE", tmp_path / "cache")
    integration.fetch_bundle.cache_clear()
    unpacked = tmp_path / "cache" / "bundles" / "go-amd64"
    unpacked.mkdir(parents=True)
    (unpacked / "bundle.toml").write_text('[bundle]\nbin_dirs = ["stale"]\n')
    (unpacked / "stale").write_text("")
    (tmp_path / "cache" / "go-linux-amd64.tar.gz").write_text("stale")

    published = io.BytesIO()
    with tarfile.open(fileobj=published, mode="w:gz") as tar:
        manifest = b'[bundle]\nbin_dirs = ["fresh"]\n'
        entry = tarfile.TarInfo("bundle.toml")
        entry.size = len(manifest)
        tar.addfile(entry, io.BytesIO(manifest))
    fetched = []

    def download(url, timeout):
        fetched.append(url)
        return io.BytesIO(published.getvalue())

    monkeypatch.setattr(integration.urllib.request, "urlopen", download)
    # Twice, as two projects of one bundle do: one download serves the run.
    for _ in range(2):
        assert integration.fetch_bundle("go", "amd64", None).bin_dirs == ["fresh"]
    assert fetched == [f"{integration.RELEASE_BASE}/rolling/go-linux-amd64.tar.gz"]
    assert not (unpacked / "stale").exists()


def test_the_integration_cache_holds_projects_only():
    """A cached bundle would cost a gigabyte per run and never be used."""
    steps = jobs("integration.yml")["integration"]["steps"]
    cached = [s["with"]["path"] for s in steps if s.get("uses", "").startswith("actions/cache@")]
    assert cached == ["~/.cache/sbom-tools-it/projects"]
