"""Every command picks the same Chrome and the same extension folder."""

import asyncio
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from praisonai_browser import launcher
from praisonai_browser.benchmark import BrowserBenchmark
from praisonai_browser.cli.commands.browser import app

HOME = "<home>"
CFT = HOME + (
    "/.praisonai/chrome-for-testing/chrome-mac-arm64/"
    "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
)
CHROMIUM = "/Applications/Chromium.app/Contents/MacOS/Chromium"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PROGRAM_FILES = r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"
LOCAL_APP_DATA = r"%LocalAppData%\Google\Chrome\Application\chrome.exe"

# (system, existing fixed files, programs in PATH, expected choice)
CHOICES = {
    "linux-path": ("Linux", [], {"google-chrome": "/opt/google-chrome"}, "/opt/google-chrome"),
    "linux-chrome-before-chromium-browser": (
        "Linux",
        [],
        {"google-chrome": "/opt/google-chrome", "chromium-browser": "/opt/chromium-browser"},
        "/opt/google-chrome",
    ),
    "linux-chromium-before-chromium-browser": (
        "Linux",
        [],
        {"chromium": "/opt/chromium", "chromium-browser": "/opt/chromium-browser"},
        "/opt/chromium",
    ),
    "linux-path-before-fixed": (
        "Linux", ["/usr/bin/google-chrome"], {"chromium": "/opt/chromium"}, "/opt/chromium"
    ),
    "linux-fixed": ("Linux", ["/usr/bin/google-chrome"], {}, "/usr/bin/google-chrome"),
    "linux-snap": ("Linux", ["/snap/bin/chromium"], {}, "/snap/bin/chromium"),
    "linux-none": ("Linux", [], {}, None),
    "mac-testing-before-chrome": ("Darwin", [CHROME, CFT], {}, CFT),
    "mac-chromium-before-chrome": ("Darwin", [CHROME, CHROMIUM], {}, CHROMIUM),
    "mac-chrome": ("Darwin", [CHROME], {}, CHROME),
    "mac-testing-before-path": ("Darwin", [CFT], {"chromium": "/opt/chromium"}, CFT),
    "mac-path": ("Darwin", [], {"chromium": "/opt/chromium"}, "/opt/chromium"),
    "windows-program-files": ("Windows", [PROGRAM_FILES], {}, PROGRAM_FILES),
    "windows-local-app-data": ("Windows", [LOCAL_APP_DATA], {}, LOCAL_APP_DATA),
    "windows-fixed-before-path": (
        "Windows", [PROGRAM_FILES], {"chrome": "/opt/chrome.exe"}, PROGRAM_FILES
    ),
    "windows-path": ("Windows", [], {"chrome": "/opt/chrome.exe"}, "/opt/chrome.exe"),
}


def add_extension(base: Path) -> str:
    folder = base / "praisonai-chrome-extension" / "dist"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text("{}")
    return str(folder)


@pytest.fixture
def places(monkeypatch, tmp_path):
    """The five folders that may hold the extension, all below tmp_path."""
    checkout = tmp_path / "holder" / "checkout"
    home, above = tmp_path / "home", tmp_path / "above"
    current = above / "current"
    package = checkout / "src" / "praisonai-browser" / "praisonai_browser"
    for folder in (home, current, package):
        folder.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(current)
    monkeypatch.setattr(launcher, "__file__", str(package / "launcher.py"))
    return {
        "home": home,
        "current": current,
        "above": above,
        "next-to-checkout": checkout.parent,
        "below-src": checkout / "src",
    }


@pytest.fixture
def started(monkeypatch, tmp_path):
    """The command line of every browser that a command tried to start."""
    commands = []

    def popen(command, *args, **kwargs):
        commands.append(command)
        raise OSError("not started in tests")

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return commands


def install(monkeypatch, system, files, programs):
    """Make only the given browsers exist, and return a path with the home filled in."""
    def fill(path):
        return path and os.path.expandvars(path.replace(HOME, os.path.expanduser("~")))

    existing = {os.path.normpath(fill(path)) for path in [*files, *programs.values()]}

    def fake(real):
        def exists(path):
            if "chrom" in os.path.basename(str(path)).lower():
                return os.path.normpath(str(path)) in existing
            return real(path)
        return exists

    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(shutil, "which", lambda name, *args, **kwargs: programs.get(name))
    monkeypatch.setattr(os.path, "exists", fake(os.path.exists))
    monkeypatch.setattr(Path, "exists", fake(Path.exists))
    return fill


def from_launcher(started):
    return launcher.find_chrome_executable()


def from_launch_command(started):
    result = CliRunner().invoke(app, ["launch", "--no-server", "--engine", "cdp", "--temp-profile"])
    if not started:
        assert "Chrome not found" in result.output, result.output
        assert result.exit_code == 1
    return started[0][0] if started else None


def from_benchmark(started):
    runner = BrowserBenchmark()

    async def no_cdp():
        return False

    runner._check_cdp_available = no_cdp
    assert asyncio.run(runner._ensure_chrome_with_extension()) is False
    return started[0][0] if started else None


@pytest.mark.parametrize("command", [from_launcher, from_launch_command, from_benchmark])
@pytest.mark.parametrize("case", CHOICES)
def test_chrome_choice(case, command, places, started, monkeypatch):
    system, files, programs, expected = CHOICES[case]
    add_extension(places["home"])
    fill = install(monkeypatch, system, files, programs)

    assert command(started) == fill(expected)


ORDER = ["home", "current", "above", "next-to-checkout", "below-src"]


@pytest.mark.parametrize("place", ORDER)
def test_extension_in_each_place(place, places):
    folder = add_extension(places[place])

    assert launcher.find_extension_path() == folder


@pytest.mark.parametrize(("first", "second"), list(zip(ORDER, ORDER[1:])))
def test_extension_order(first, second, places):
    expected = add_extension(places[first])
    add_extension(places[second])

    assert launcher.find_extension_path() == expected


def test_extension_needs_a_manifest(places):
    (places["home"] / "praisonai-chrome-extension" / "dist").mkdir(parents=True)

    assert launcher.find_extension_path() is None


def test_extension_search_survives_a_shallow_install(places, monkeypatch):
    monkeypatch.setattr(launcher, "__file__", os.path.abspath("/praisonai_browser/launcher.py"))

    assert launcher.find_extension_path() is None


@pytest.mark.parametrize("command", [from_launch_command, from_benchmark])
@pytest.mark.parametrize("place", ORDER)
def test_commands_load_the_same_extension(command, place, places, started, monkeypatch):
    folder = add_extension(places[place])
    install(monkeypatch, "Linux", [], {"google-chrome": "/opt/google-chrome"})

    command(started)

    assert f"--load-extension={folder}" in started[0]
