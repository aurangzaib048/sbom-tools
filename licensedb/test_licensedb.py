"""Offline checks for the license database generator.

Run from the repository root:

    uv run --project licensedb pytest licensedb

The drift check is the one that matters. The generator's version lists live
here and the lifecycle table lives in sbomify-action, so a distro release added
to one and not the other drifts silently: a database built with no lifecycle
data attached, or a supported release that never gets a database at all. A
Dependabot bump of sbomify-action that brings a new release fails here, which
says exactly which repository config to add.
"""

from __future__ import annotations

import calendar
import gzip
import io
import json
import lzma
import sys
import tarfile
import threading
from datetime import date
from pathlib import Path

import license_expression
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate  # noqa: E402
import matrix  # noqa: E402
from sbomify_action._enrichment import license_normalizer  # noqa: E402
from sbomify_action._enrichment.lifecycle_data import DISTRO_LIFECYCLE  # noqa: E402


def _end_of(value: str) -> date | None:
    """The last day a lifecycle date could mean: '2026-10' is all of October.

    lifecycle_data.py allows 'YYYY-MM-DD', 'YYYY-MM' and 'YYYY-Qn'. Resolving to
    the upper bound keeps "has this passed?" conservative.
    """
    text = value.strip()
    try:
        if len(text) == 10:
            return date.fromisoformat(text)
        if len(text) == 7 and text[4] == "-":
            year = int(text[:4])
            month = int(text[6]) * 3 if text[5] == "Q" else int(text[5:])
            return date(year, month, calendar.monthrange(year, month)[1])
    except ValueError:
        return None
    return None


def _generator_versions() -> dict[str, set[str]]:
    # Only distros where the generator pins an explicit per-version config are
    # comparable. Alpine builds its repository URL straight from the version
    # string, and Wolfi is a rolling release, so neither has a list of its own.
    versions = {
        "ubuntu": set(generate.UBUNTU_CODENAMES),
        "debian": set(generate.DEBIAN_CODENAMES),
    }
    for distro, repos in generate.RPM_DISTRO_REPOS.items():
        versions[distro] = set(repos)
    return versions


@pytest.mark.parametrize("distro", sorted(_generator_versions()))
def test_generator_and_lifecycle_table_agree(distro):
    built = _generator_versions()[distro]
    tracked = set(DISTRO_LIFECYCLE.get(distro, {}))

    untracked = sorted(built - tracked)
    assert not untracked, (
        f"{distro} {untracked}: the generator builds these but sbomify-action's lifecycle_data.py has no entry"
    )

    # Lifecycle data for a release the generator no longer builds is expected:
    # SBOMs of old images still name it. Only a supported one is a gap.
    today = date.today()
    missing = []
    for version in sorted(tracked - built):
        eol_raw = DISTRO_LIFECYCLE[distro][version].get("end_of_life")
        eol = _end_of(eol_raw) if eol_raw else None
        if eol is None or eol >= today:
            missing.append(version)
    assert not missing, (
        f"{distro} {missing}: sbomify-action tracks these and they are still supported, "
        f"but the generator has no repository configured for them"
    )


def test_matrix_covers_every_distro_the_generator_accepts():
    entries = matrix.build_matrix()
    assert len(entries) == len({(e["distro"], e["version"]) for e in entries}), "duplicate matrix entries"
    distros = {e["distro"] for e in entries}
    assert distros == {"alpine", "amazonlinux", "centos", "debian", "ubuntu", "rocky", "almalinux", "fedora", "wolfi"}


# sbomify-action looks packages up by these exact strings. A change here is a
# change to the database format and has to land in the action as well.
@pytest.mark.parametrize(
    "purl, expected",
    [
        (
            generate.make_apk_purl("musl", "1.2.5-r0", "3.20"),
            "pkg:apk/alpine/musl@1.2.5-r0?arch=x86_64&distro=alpine-3.20",
        ),
        (
            generate.make_deb_purl("bash", "5.2-1", "debian", "12"),
            "pkg:deb/debian/bash@5.2-1?arch=amd64&distro=debian-12",
        ),
        (
            generate.make_rpm_purl("bash", "5.1.8", "9.el9", "rocky", "9"),
            "pkg:rpm/rocky/bash@5.1.8-9.el9?arch=x86_64&distro=rocky-9",
        ),
        (
            generate.make_wolfi_purl("glibc", "2.40-r1"),
            "pkg:apk/wolfi/glibc@2.40-r1?arch=x86_64",
        ),
    ],
)
def test_purl_keys(purl, expected):
    assert purl == expected


COPYRIGHT = """Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/

Files: *
Copyright: Example
License: MIT
"""


def test_the_license_names_are_loaded_before_the_threads_start(monkeypatch, tmp_path):
    built_in_main_thread = []

    class Tokenizer(license_expression.AdvancedTokenizer):
        def __init__(self):
            built_in_main_thread.append(threading.current_thread() is threading.main_thread())
            super().__init__()

    monkeypatch.setattr(license_expression, "AdvancedTokenizer", Tokenizer)
    monkeypatch.setattr(license_normalizer._spdx_licensing, "advanced_tokenizer", None)
    packages = [{"Package": f"p{n}", "Version": "1", "Filename": f"pool/main/p/p/p{n}_1_amd64.deb"} for n in range(20)]
    monkeypatch.setattr(generate, "fetch_ubuntu_packages", lambda codename, component, pocket: iter(packages))
    monkeypatch.setattr(generate, "download_and_extract_deb", lambda *_: COPYRIGHT)
    argv = ["generate.py", "--distro", "ubuntu", "--version", "24.04", "--output", str(tmp_path / "db.json.gz")]
    monkeypatch.setattr(sys, "argv", argv)

    generate.main()
    assert built_in_main_thread == [True]


def test_parse_apkindex():
    index = "P:musl\nV:1.2.5-r0\nL:MIT\n\nP:zlib\nV:1.3.1-r1\nL:Zlib\n"
    assert [p["P"] for p in generate.parse_apkindex(index)] == ["musl", "zlib"]


def test_parse_deb822_continuation_lines():
    text = "Package: bash\nDescription: GNU shell\n more text\n\nPackage: dash\n"
    stanzas = list(generate.parse_deb822(text))
    assert [s["Package"] for s in stanzas] == ["bash", "dash"]
    assert stanzas[0]["Description"] == "GNU shell\nmore text"


INDEXES = ("APKINDEX.tar.gz", "Packages.gz", "Packages.xz", "mirror.list", "repomd.xml", "primary.xml.gz")


class FakeMirror:
    """Stands in for the session: every index it is asked for holds `size` packages of its own."""

    def __init__(self, size: int = 1, unreachable: tuple[str, ...] = ()):
        self.size, self.unreachable = size, unreachable
        self.requested: list[str] = []

    def get(self, url: str, **_kwargs) -> requests.Response:
        self.requested.append(url)
        response = requests.Response()
        response.url = url
        response.status_code = 503 if url.endswith(self.unreachable) else 200
        response.raw = io.BytesIO(self.content(url))
        return response

    def indexes(self) -> list[str]:
        return [url for url in self.requested if url.endswith(INDEXES)]

    def content(self, url: str) -> bytes:
        names = [f"p{len(self.requested)}-{n}" for n in range(self.size)]
        if url.endswith("APKINDEX.tar.gz"):
            index = "".join(f"P:{n}\nV:1-r0\nL:MIT\n\n" for n in names).encode()
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
                entry = tarfile.TarInfo("APKINDEX")
                entry.size = len(index)
                tar.addfile(entry, io.BytesIO(index))
            return buffer.getvalue()
        if "/Packages." in url:
            index = "".join(
                f"Package: {n}\nVersion: 1\nFilename: pool/main/p/{n}/{n}_1_amd64.deb\n\n" for n in names
            ).encode()
            return lzma.compress(index) if url.endswith(".xz") else gzip.compress(index)
        if url.endswith("mirror.list"):
            return b"https://mirror.example/repo/\n"
        if url.endswith("repomd.xml"):
            return (
                b'<repomd xmlns="http://linux.duke.edu/metadata/repo"><data type="primary">'
                b'<location href="repodata/primary.xml.gz"/></data></repomd>'
            )
        if url.endswith("primary.xml.gz"):
            packages = "".join(
                f'<package type="rpm"><name>{n}</name><arch>x86_64</arch><version epoch="0" ver="1" rel="1"/>'
                f"<format><rpm:license>MIT</rpm:license></format></package>"
                for n in names
            )
            return gzip.compress(
                '<metadata xmlns="http://linux.duke.edu/metadata/common" '
                f'xmlns:rpm="http://linux.duke.edu/metadata/rpm">{packages}</metadata>'.encode()
            )
        return COPYRIGHT.encode()


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run the generator against a mirror. Returns the packages it wrote, or None."""

    def run(mirror: FakeMirror, distro: str, version: str, *options: str):
        monkeypatch.setattr(generate, "SESSION", mirror)
        monkeypatch.setattr(generate, "UNREADABLE_PACKAGES", [], raising=False)
        output = tmp_path / "out" / f"{distro}-{version}.json.gz"
        output.parent.mkdir(exist_ok=True)
        argv = ["generate.py", "--distro", distro, "--version", version, "--output", str(output), *options]
        monkeypatch.setattr(sys, "argv", argv)
        try:
            generate.main()
        except (Exception, SystemExit) as e:
            print(f"refused: {e}")
            assert not list(output.parent.iterdir()), "a refused run left a file to upload"
            return None
        with gzip.open(output, "rt") as f:
            return json.load(f)["packages"]

    return run


@pytest.mark.parametrize(
    "distro, version",
    [
        ("alpine", "3.20"),
        ("wolfi", "rolling"),
        ("debian", "11"),
        ("debian", "12"),
        ("ubuntu", "22.04"),
        ("rocky", "9"),
        ("amazonlinux", "2023"),
    ],
)
def test_a_database_that_lost_a_source_is_not_written(run, distro, version):
    healthy = FakeMirror()
    assert run(healthy, distro, version)
    Path(sys.argv[sys.argv.index("--output") + 1]).unlink()
    assert healthy.indexes()
    for index in healthy.indexes():
        assert run(FakeMirror(unreachable=(index,)), distro, version) is None, index


@pytest.fixture
def last_published(tmp_path):
    def last_published(size: int) -> tuple[str, str]:
        path = tmp_path / "last.json.gz"
        with gzip.open(path, "wt") as f:
            json.dump({"packages": {str(n): {} for n in range(size)}}, f)
        return "--last-published", str(path)

    return last_published


@pytest.mark.parametrize(
    "before, after, written",
    [
        # The largest drop between two published copies that were both right.
        (16449, 14849, True),
        (1000, 800, True),
        (1000, 799, False),
        (1000, 2000, True),
    ],
)
def test_a_much_smaller_database_is_not_written(run, last_published, before, after, written):
    packages = run(FakeMirror(size=after), "wolfi", "rolling", *last_published(before))
    assert (packages is not None) == written


def test_a_person_can_allow_a_smaller_database_but_not_an_empty_one(run, last_published):
    assert len(run(FakeMirror(size=10), "wolfi", "rolling", *last_published(1000), "--allow-shrink")) == 10
    Path(sys.argv[sys.argv.index("--output") + 1]).unlink()
    assert run(FakeMirror(size=0), "wolfi", "rolling", "--allow-shrink") is None
    assert run(FakeMirror(unreachable=("APKINDEX.tar.gz",)), "wolfi", "rolling", "--allow-shrink") is None


@pytest.mark.parametrize("size, written", [(200, True), (100, False)])
def test_packages_lost_to_failed_downloads_are_counted(run, size, written):
    # Neither copy of the copyright file of one package in each index can be
    # had: half a percent of the packages, or one percent.
    mirror = FakeMirror(size=size, unreachable=("-7_1/copyright", "-7_1_amd64.deb"))
    packages = run(mirror, "ubuntu", "22.04")
    assert (packages is not None) == written
    if packages:
        assert len(packages) == len(mirror.indexes()) * (size - 1)
