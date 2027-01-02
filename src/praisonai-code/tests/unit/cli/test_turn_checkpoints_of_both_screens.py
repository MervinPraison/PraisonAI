"""The REPL and the TUI open the checkpoints of a session in the same way."""
import pytest

from praisonai_code.cli.features import session_checkpoints
from praisonai_code.cli.interactive.async_tui import AsyncTUI, AsyncTUIConfig
from praisonai_code.cli.interactive.repl import InteractiveREPL, REPLConfig


@pytest.fixture(params=["repl", "tui"])
def screen(request, monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PRAISONAI_CHECKPOINTS", raising=False)
    monkeypatch.delenv("PRAISONAI_WORKSPACE", raising=False)
    monkeypatch.chdir(tmp_path)

    def make(workspace="w", verbose=True, session_id=None):
        if request.param == "repl":
            ui = InteractiveREPL(REPLConfig(workspace=workspace, verbose=verbose))
            ui._session_id = session_id
        else:
            ui = AsyncTUI(AsyncTUIConfig(workspace=workspace, debug=verbose, show_logo=False))
            ui.session_id = session_id
        return ui

    make.name = request.param
    make.folder = tmp_path
    return make


@pytest.fixture
def built(monkeypatch):
    built = []

    class Manager:
        enabled = True

        def __init__(self, options):
            self.options, self.labels = options, []

        def checkpoint_turn(self, label):
            self.labels.append(label)
            if label == "boom":
                raise OSError("disk full")

    def from_config(**options):
        built.append(Manager(options))
        return built[-1]

    monkeypatch.setattr(session_checkpoints.SessionCheckpointManager, "from_config", from_config)
    return built


def test_built_once_with_these_options(screen, built, monkeypatch):
    ui = screen()
    assert not built
    ui._checkpoint_turn("one")
    ui._checkpoint_turn("boom")  # must not break the turn
    assert ui._get_checkpoints() is built[0] and len(built) == 1
    assert built[0].labels == ["session start", "one", "boom"]
    options = dict(built[0].options)
    store = options.pop("session_store")
    assert isinstance(options.pop("config"), dict)
    assert options == {"workspace_dir": "w", "verbose": True, "session_id": screen.name, "default": True}
    ui._conversation_history.append({"role": "user", "content": "hi"})
    assert store.get_messages("any") == [{"role": "user", "content": "hi"}]
    ui._agent = agent = type("A", (), {"chat_history": [{"role": "user", "content": "hi"}]})()
    store.clear_messages("any")
    assert agent.chat_history == [] == ui._conversation_history


def test_folder_and_session_id(screen, built, monkeypatch):
    screen(workspace=None, session_id="mine")._get_checkpoints()
    assert built[0].options["workspace_dir"] == str(screen.folder)
    assert built[0].options["session_id"] == "mine"
    monkeypatch.setenv("PRAISONAI_WORKSPACE", "elsewhere")
    screen()._get_checkpoints()
    assert built[1].options["workspace_dir"] == "elsewhere"


@pytest.mark.parametrize("how", ["off", "error"])
def test_off_or_broken_is_none_and_not_tried_again(screen, monkeypatch, how):
    tried = []

    def from_config(**options):
        tried.append(1)
        if how == "error":
            raise RuntimeError("no git")
        return type("Off", (), {"enabled": False})()

    monkeypatch.setattr(session_checkpoints.SessionCheckpointManager, "from_config", from_config)
    ui = screen()
    ui._checkpoint_turn("one")
    assert ui._get_checkpoints() is None and tried == [1]


def test_config_that_cannot_be_read(screen, built, monkeypatch):
    monkeypatch.setattr("praisonai_code.cli.configuration.resolver.resolve_config",
                        lambda: (_ for _ in ()).throw(ValueError("bad yaml")))
    screen()._get_checkpoints()
    assert built[0].options["config"] is None


def test_both_screens_share_the_methods():
    for name in ("_get_checkpoints", "_checkpoint_turn"):
        assert getattr(InteractiveREPL, name) is getattr(AsyncTUI, name), name
