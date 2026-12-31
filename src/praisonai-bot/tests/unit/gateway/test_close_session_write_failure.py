import pytest

from praisonaiagents.gateway import GatewayConfig, SessionConfig
from praisonaiagents.session import SqliteTranscriptStore
from praisonai_bot.gateway.server import GatewayMessage, WebSocketGateway


@pytest.fixture(autouse=True)
def _own_home(tmp_path_factory, monkeypatch):
    """A failed write is salvaged in PRAISONAI_HOME, not in the store's folder."""
    home = tmp_path_factory.mktemp('home')
    monkeypatch.setenv('PRAISONAI_HOME', str(home))
    return home


def make_gateway(tmp_path):
    config = GatewayConfig(session_config=SessionConfig(persist=True, persist_path=str(tmp_path)))
    gateway = WebSocketGateway(config=config)
    assert isinstance(gateway._session_store, SqliteTranscriptStore)
    session = gateway.create_session('agent', 'client', 'session')
    session.add_message(GatewayMessage(content='live', sender_id='user', session_id='session'))
    return gateway, session


def test_failed_close_snapshot_does_not_override_a_later_one(tmp_path, monkeypatch):
    gateway, session = make_gateway(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(gateway._session_store, '_write_row', lambda *a, **k: False)
        assert gateway.close_session('session') is False
    session.add_message(GatewayMessage(content='after', sender_id='user', session_id='session'))
    assert gateway.close_session('session') is True
    resumed = gateway.create_session('agent', 'client2', 'session')
    assert [m.content for m in resumed.get_messages()] == ['live', 'after']


def test_refused_closes_keep_one_snapshot_that_a_restart_restores(tmp_path, monkeypatch, _own_home):
    gateway, session = make_gateway(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(gateway._session_store, '_write_row', lambda *a, **k: False)
        for number in range(5):  # every sweep tries again
            session.add_message(GatewayMessage(content=str(number), sender_id='user', session_id='session'))
            assert gateway.close_session('session') is False
    assert len(list(_own_home.rglob('session_spill/*.json'))) == 1

    restarted = WebSocketGateway(config=gateway.config)
    resumed = restarted.create_session('agent', 'client2', 'session')
    assert [m.content for m in resumed.get_messages()] == ['live', '0', '1', '2', '3', '4']


def test_session_whose_every_write_was_refused_is_resumed(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(SqliteTranscriptStore, '_write_row', lambda *a, **k: False)
        gateway, _ = make_gateway(tmp_path)
        assert gateway.close_session('session') is False
    restarted = WebSocketGateway(config=gateway.config)
    resumed, _ = restarted.resume_or_create_session('session', 'agent', 'client2')
    assert [m.content for m in resumed.get_messages()] == ['live']


@pytest.mark.parametrize('failure', ['false', 'exception'])
def test_failed_close_retains_active_session(tmp_path, monkeypatch, failure):
    gateway, session = make_gateway(tmp_path)
    def fail(*args, **kwargs):
        if failure == 'exception':
            raise OSError('controlled failure')
        return False
    with monkeypatch.context() as m:
        m.setattr(gateway._session_store, '_write_row', fail)
        assert gateway.close_session('session') is False
    assert gateway.get_session('session') is session
    assert session.is_active
    assert [m.content for m in session.get_messages()] == ['live']
    assert 'session' not in gateway._session_ttls


def test_successful_close_persists_inactive_snapshot(tmp_path):
    gateway, session = make_gateway(tmp_path)
    assert gateway.close_session('session') is True
    assert not session.is_active
    assert gateway.get_session('session') is None
    saved = gateway._session_store.get_session('session')
    assert saved.messages[-1].metadata['session_data']['is_active'] is False
    resumed = gateway.create_session('agent', 'client2', 'session')
    assert [m.content for m in resumed.get_messages()] == ['live']
