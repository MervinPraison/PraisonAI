"""How each command picks Chrome and the extension folder."""

import asyncio
import ntpath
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
CFT = os.path.join(
    HOME,
    ".praisonai/chrome-for-testing/chrome-mac-arm64/"
    "Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
)
CHROMIUM = "/Applications/Chromium.app/Contents/MacOS/Chromium"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PROGRAM_FILES = r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"
PROGRAM_FILES_X86 = r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
LOCAL_APP_DATA = r"%LocalAppData%\Google\Chrome\Application\chrome.exe"

# (system, existing fixed files, programs in PATH, expected choice)
CHOICES = {
    "linux-path": ("Linux", [], {"google-chrome": "/opt/google-chrome"}, "/opt/google-chrome"),
    "linux-chromium-before-chrome": (
        "Linux",
        [],
        {"google-chrome": "/opt/google-chrome", "chromium": "/opt/chromium"},
        "/opt/chromium",
    ),
    "linux-chromium-browser-first": (
        "Linux",
        [],
        {"chromium": "/opt/chromium", "chromium-browser": "/opt/chromium-browser"},
        "/opt/chromium-browser",
    ),
    "linux-path-before-fixed": (
        "Linux", ["/usr/bin/google-chrome"], {"chromium": "/opt/chromium"}, "/opt/chromium"
    ),
    "linux-fixed": ("Linux", ["/usr/bin/google-chrome"], {}, "/usr/bin/google-chrome"),
    "linux-snap": ("Linux", ["/snap/bin/chromium"], {}, "/snap/bin/chromium"),
    "linux-fixed-chromium-before-chrome": (
        "Linux", ["/usr/bin/google-chrome", "/usr/bin/chromium"], {}, "/usr/bin/chromium"
    ),
    "linux-none": ("Linux", [], {}, None),
    "mac-testing-before-chrome": ("Darwin", [CHROME, CFT], {}, CFT),
    "mac-chromium-before-chrome": ("Darwin", [CHROME, CHROMIUM], {}, CHROMIUM),
    "mac-chrome": ("Darwin", [CHROME], {}, CHROME),
    "mac-testing-before-path": ("Darwin", [CFT], {"chromium": "/opt/chromium"}, CFT),
    "windows-program-files": ("Windows", [PROGRAM_FILES], {}, PROGRAM_FILES),
    "windows-local-app-data": ("Windows", [LOCAL_APP_DATA], {}, LOCAL_APP_DATA),
    "windows-unset-variable": ("Windows", [PROGRAM_FILES_X86], {}, None),
}


# With branded Chrome installed, what each caller picks when PATH has another browser.
PATH_BESIDE_CHROME = [
    ("Darwin", CHROME, "chromium"),
    ("Darwin", CHROME, "chromium-browser"),
    ("Darwin", CHROME, "chrome"),
    ("Windows", PROGRAM_FILES, "chromium"),
    ("Windows", PROGRAM_FILES, "chrome"),
]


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
    if system == "Windows":
        monkeypatch.setattr(os.path, "expandvars", ntpath.expandvars)
        monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
        monkeypatch.setenv("LocalAppData", r"C:\Users\me\AppData\Local")
        monkeypatch.delenv("ProgramFiles(x86)", raising=False)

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
        assert "not found" in result.output, result.output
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


@pytest.mark.parametrize(("system", "installed", "name"), PATH_BESIDE_CHROME)
def test_only_the_launcher_takes_path_before_branded_chrome(
    system, installed, name, places, started, monkeypatch
):
    add_extension(places["home"])
    fill = install(monkeypatch, system, [installed], {name: "/opt/" + name})

    assert from_launcher(started) == "/opt/" + name
    assert from_launch_command(started) == fill(installed)
    started.clear()
    assert from_benchmark(started) == fill(installed)


def test_launcher_keeps_chromium_over_a_stable_only_name_in_path(places, monkeypatch):
    install(monkeypatch, "Linux", ["/usr/bin/chromium"], {"google-chrome-stable": "/opt/stable"})

    assert launcher.find_chrome_executable() == "/usr/bin/chromium"


COMMANDS = [from_launcher, from_launch_command, from_benchmark]
LINUX_NAMES = ["chromium-browser", "chromium", "chrome", "google-chrome", "google-chrome-stable"]
LAUNCHER_NAMES = ["chromium-browser", "chromium", "chrome", "google-chrome"]


@pytest.mark.parametrize(("system", "command", "names"), [
    ("Linux", from_launcher, LAUNCHER_NAMES),
    *[("Linux", command, LINUX_NAMES) for command in (from_launch_command, from_benchmark)],
    *[(system, from_launcher, LAUNCHER_NAMES) for system in ("Darwin", "Windows")],
    *[(system, command, []) for system in ("Darwin", "Windows")
      for command in (from_launch_command, from_benchmark)],
    ("FreeBSD", from_benchmark, []),
])
def test_names_looked_up_in_path(system, command, names, places, started, monkeypatch):
    add_extension(places["home"])
    install(monkeypatch, system, [], {})
    asked = []
    monkeypatch.setattr(shutil, "which", lambda name, *args, **kwargs: asked.append(name))

    assert command(started) is None
    assert asked == names


# The folders each caller searches, in order. Adding one changes what code can be loaded.
FOLDERS = {
    from_launcher: ["home", "current", "above", "next-to-checkout"],
    from_launch_command: ["home", "current", "below-src"],
    from_benchmark: ["home", "next-to-checkout"],
}
EVERY_FOLDER = ["home", "current", "above", "next-to-checkout", "below-src"]


def loaded_extension(command, started, monkeypatch):
    if command is from_launcher:
        return launcher.find_extension_path()
    install(monkeypatch, "Linux", [], {"google-chrome": "/opt/google-chrome"})
    command(started)
    flags = [arg for line in started for arg in line if arg.startswith("--load-extension=")]
    return flags[0].split("=", 1)[1] if flags else None


@pytest.mark.parametrize("place", EVERY_FOLDER)
@pytest.mark.parametrize("command", COMMANDS)
def test_folders_each_caller_searches(command, place, places, started, monkeypatch):
    folder = add_extension(places[place])

    expected = folder if place in FOLDERS[command] else None
    assert loaded_extension(command, started, monkeypatch) == expected


@pytest.mark.parametrize(("command", "first", "second"), [
    (command, first, second)
    for command, folders in FOLDERS.items()
    for first, second in zip(folders, folders[1:])
])
def test_extension_order(command, first, second, places, started, monkeypatch):
    expected = add_extension(places[first])
    add_extension(places[second])

    assert loaded_extension(command, started, monkeypatch) == expected


def test_extension_needs_a_manifest(places):
    (places["home"] / "praisonai-chrome-extension" / "dist").mkdir(parents=True)

    assert launcher.find_extension_path() is None


def test_extension_search_survives_a_shallow_install(places, monkeypatch):
    monkeypatch.setattr(launcher, "__file__", os.path.abspath("/praisonai_browser/launcher.py"))

    assert launcher.find_extension_path() is None
