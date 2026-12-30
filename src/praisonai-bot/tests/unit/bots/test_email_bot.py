"""
Unit tests for EmailBot implementation.

Tests cover:
- Platform registry resolution
- Lazy import
- YAML config validation
- EmailBot class structure and BotProtocol compliance
- Auto-reply detection
- Blocked sender detection
"""

import pytest
from unittest.mock import MagicMock, patch, AsyncMock
import email
from email.mime.text import MIMEText


class TestEmailPlatformRegistry:
    """Test email platform registration in SDK."""
    
    def test_email_in_builtin_platforms(self):
        """Verify email is registered in _BUILTIN_PLATFORMS."""
        from praisonai_bot.bots._registry import _BUILTIN_PLATFORMS
        
        assert "email" in _BUILTIN_PLATFORMS
        loader = _BUILTIN_PLATFORMS["email"]
        assert callable(loader)
        assert loader.__name__ == "_email_loader"
    
    def test_resolve_adapter_returns_email_bot(self):
        """Verify resolve_adapter('email') returns EmailBot class."""
        from praisonai_bot.bots import EmailBot
        from praisonai_bot.bots._registry import resolve_adapter
        
        cls = resolve_adapter("email")
        assert cls is EmailBot
    
    def test_list_platforms_includes_email(self):
        """Verify list_platforms() includes email."""
        from praisonai_bot.bots._registry import list_platforms
        
        platforms = list_platforms()
        assert "email" in platforms


class TestEmailLazyImport:
    """Test lazy import of EmailBot."""
    
    def test_lazy_import_from_bots_module(self):
        """Verify EmailBot can be imported from praisonai_bot.bots."""
        from praisonai_bot.bots import EmailBot
        
        assert EmailBot is not None
        assert EmailBot.__name__ == "EmailBot"
    
    def test_email_bot_in_all(self):
        """Verify EmailBot is in __all__."""
        from praisonai_bot.bots import __all__
        
        assert "EmailBot" in __all__


class TestEmailTokenEnvMap:
    """Test email token environment variable mapping."""
    
    def test_email_in_token_env_map(self):
        """Verify email is in _TOKEN_ENV_MAP."""
        from praisonai_bot.bots.bot import _TOKEN_ENV_MAP
        
        assert "email" in _TOKEN_ENV_MAP
        assert _TOKEN_ENV_MAP["email"] == "EMAIL_APP_PASSWORD"
    
    def test_email_in_extra_env_map(self):
        """Verify email extras are in _EXTRA_ENV_MAP."""
        from praisonai_bot.bots.bot import _EXTRA_ENV_MAP
        
        assert "email" in _EXTRA_ENV_MAP
        assert "email_address" in _EXTRA_ENV_MAP["email"]
        assert "imap_server" in _EXTRA_ENV_MAP["email"]
        assert "smtp_server" in _EXTRA_ENV_MAP["email"]


class TestEmailYamlValidation:
    """Test YAML config validation for email platform."""
    
    def test_valid_platforms_includes_email(self):
        """Verify email is in valid_platforms set."""
        from praisonai_bot.bots._config_schema import validate_bot_config
        
        # This should not raise
        config = validate_bot_config({
            "channels": {
                "email": {"token": "test_token"}
            }
        })
        assert "email" in config.channels
    
    def test_yaml_schema_accepts_email_channel(self):
        """Verify BotYamlSchema accepts email channel."""
        from praisonai_bot.bots._config_schema import BotYamlSchema
        
        schema = BotYamlSchema(
            channels={"email": {"token": "test"}}
        )
        assert "email" in schema.channels


class TestEmailBotStructure:
    """Test EmailBot class structure and properties."""
    
    def test_email_bot_has_required_properties(self):
        """Verify EmailBot has required BotProtocol properties."""
        from praisonai_bot.bots import EmailBot
        
        bot = EmailBot(
            token="test_token",
            email_address="test@example.com",
        )
        
        assert hasattr(bot, "is_running")
        assert hasattr(bot, "platform")
        assert hasattr(bot, "bot_user")
        assert bot.platform == "email"
        assert bot.is_running is False
    
    def test_email_bot_has_required_methods(self):
        """Verify EmailBot has required BotProtocol methods."""
        from praisonai_bot.bots import EmailBot
        
        bot = EmailBot(
            token="test_token",
            email_address="test@example.com",
        )
        
        # Lifecycle
        assert hasattr(bot, "start")
        assert hasattr(bot, "stop")
        
        # Agent management
        assert hasattr(bot, "set_agent")
        assert hasattr(bot, "get_agent")
        
        # Messaging
        assert hasattr(bot, "send_message")
        assert hasattr(bot, "edit_message")
        assert hasattr(bot, "delete_message")
        
        # Events
        assert hasattr(bot, "on_message")
        assert hasattr(bot, "on_command")
        
        # Health
        assert hasattr(bot, "probe")
        assert hasattr(bot, "health")
    
    def test_email_bot_accepts_config(self):
        """Verify EmailBot accepts BotConfig."""
        from praisonai_bot.bots import EmailBot
        from praisonaiagents.bots import BotConfig
        
        config = BotConfig(
            token="test_token",
            polling_interval=60.0,
        )
        
        bot = EmailBot(
            token="test_token",
            email_address="test@example.com",
            config=config,
        )
        
        assert bot.config.polling_interval == 60.0


class TestEmailBotAutoReplyDetection:
    """Test auto-reply email detection."""
    
    def test_detects_auto_submitted_header(self):
        """Verify bot detects Auto-Submitted header."""
        from praisonai_bot.bots import EmailBot
        
        bot = EmailBot(token="test", email_address="test@example.com")
        
        msg = MIMEText("Test body")
        msg["Auto-Submitted"] = "auto-replied"
        
        assert bot._is_auto_reply(msg) is True
    
    def test_detects_x_auto_reply_header(self):
        """Verify bot detects X-Auto-Reply header."""
        from praisonai_bot.bots import EmailBot
        
        bot = EmailBot(token="test", email_address="test@example.com")
        
        msg = MIMEText("Test body")
        msg["X-AutoReply"] = "yes"
        
        assert bot._is_auto_reply(msg) is True
    
    def test_normal_email_not_auto_reply(self):
        """Verify normal email is not detected as auto-reply."""
        from praisonai_bot.bots import EmailBot
        
        bot = EmailBot(token="test", email_address="test@example.com")
        
        msg = MIMEText("Test body")
        msg["From"] = "user@example.com"
        msg["Subject"] = "Hello"
        
        assert bot._is_auto_reply(msg) is False


class TestEmailBotBlockedSenders:
    """Test blocked sender detection."""
    
    def test_blocks_mailer_daemon(self):
        """Verify bot blocks MAILER-DAEMON."""
        from praisonai_bot.bots import EmailBot
        
        bot = EmailBot(token="test", email_address="test@example.com")
        
        assert bot._is_blocked_sender("MAILER-DAEMON@example.com") is True
        assert bot._is_blocked_sender("mailer-daemon@example.com") is True
    
    def test_blocks_noreply(self):
        """Verify bot blocks noreply addresses."""
        from praisonai_bot.bots import EmailBot
        
        bot = EmailBot(token="test", email_address="test@example.com")
        
        assert bot._is_blocked_sender("noreply@example.com") is True
        assert bot._is_blocked_sender("no-reply@example.com") is True
        assert bot._is_blocked_sender("donotreply@example.com") is True
    
    def test_allows_normal_sender(self):
        """Verify bot allows normal senders."""
        from praisonai_bot.bots import EmailBot
        
        bot = EmailBot(token="test", email_address="test@example.com")
        
        assert bot._is_blocked_sender("user@example.com") is False
        assert bot._is_blocked_sender("support@company.com") is False


class TestEmailBotBodyExtraction:
    """Test email body extraction."""
    
    def test_extracts_plain_text_body(self):
        """Verify bot extracts plain text body."""
        from praisonai_bot.bots import EmailBot
        
        bot = EmailBot(token="test", email_address="test@example.com")
        
        msg = MIMEText("Hello, this is a test email.")
        body = bot._extract_body(msg)
        
        assert "Hello, this is a test email." in body
    
    def test_extracts_plain_from_multipart(self):
        """Verify bot extracts plain text from multipart email."""
        from praisonai_bot.bots import EmailBot
        from email.mime.multipart import MIMEMultipart
        
        bot = EmailBot(token="test", email_address="test@example.com")
        
        msg = MIMEMultipart("alternative")
        msg.attach(MIMEText("Plain text version", "plain"))
        msg.attach(MIMEText("<p>HTML version</p>", "html"))
        
        body = bot._extract_body(msg)
        
        assert "Plain text version" in body


class TestEmailBotCommandHandler:
    """Test command handler registration."""
    
    def test_on_command_decorator(self):
        """Verify on_command decorator registers handler."""
        from praisonai_bot.bots import EmailBot
        
        bot = EmailBot(token="test", email_address="test@example.com")
        
        @bot.on_command("status")
        async def handle_status(message):
            pass
        
        assert "status" in bot._command_handlers
        assert bot._command_handlers["status"] == handle_status
    
    def test_on_message_handler(self):
        """Verify on_message registers handler."""
        from praisonai_bot.bots import EmailBot
        
        bot = EmailBot(token="test", email_address="test@example.com")
        
        @bot.on_message
        def handle_message(message):
            pass
        
        assert handle_message in bot._message_handlers


class TestBotWrapperEmailSupport:
    """Test Bot wrapper supports email platform."""
    
    def test_bot_wrapper_accepts_email_platform(self):
        """Verify Bot('email', ...) works."""
        from praisonai_bot.bots import Bot
        
        bot = Bot("email", token="test_token")
        assert bot.platform == "email"


class FakeInbox:
    """An IMAP inbox where sequence numbers shift when a message is removed."""

    def __init__(self):
        self.uid_validity = b"1"
        self.next_uid = 1
        self.messages = []  # In sequence number order

    def deliver(self, subject):
        msg = MIMEText("Hi")
        msg["From"] = "user@example.com"
        msg["Subject"] = subject
        msg["Message-ID"] = f"<{subject}@example.com>"
        self.messages.append(
            {"uid": self.next_uid, "subject": subject, "raw": msg.as_bytes(), "seen": False}
        )
        self.next_uid += 1

    def remove(self, subject):
        self.messages = [m for m in self.messages if m["subject"] != subject]

    def _numbered(self, by_uid):
        return [
            (str(m["uid"] if by_uid else i).encode(), m)
            for i, m in enumerate(self.messages, 1)
        ]

    def _search(self, by_uid, criteria="UNSEEN"):
        return "OK", [
            b" ".join(
                n for n, m in self._numbered(by_uid)
                if criteria == "ALL" or not m["seen"]
            )
        ]

    def _fetch(self, number, by_uid):
        for n, m in self._numbered(by_uid):
            if n == number:
                m["seen"] = True
                return "OK", [(n + b" (RFC822 {%d}" % len(m["raw"]), m["raw"]), b")"]
        return "OK", [None]

    def login(self, user, password):
        return "OK", [b""]

    def select(self, mailbox):
        return "OK", [str(len(self.messages)).encode()]

    def response(self, code):
        return code, [self.uid_validity if code == "UIDVALIDITY" else None]

    def search(self, charset, *criteria):
        return self._search(by_uid=False)

    def fetch(self, message_set, message_parts):
        return self._fetch(message_set, by_uid=False)

    def uid(self, command, *args):
        if command == "SEARCH":
            return self._search(by_uid=True, criteria=args[-1])
        return self._fetch(args[0], by_uid=True)

    def logout(self):
        return "BYE", [b""]


class TestEmailBotPolling:
    """Test which unread emails a poll hands to the bot."""

    @pytest.fixture
    def inbox(self):
        return FakeInbox()

    @pytest.fixture
    def bot(self):
        from praisonai_bot.bots import EmailBot

        bot = EmailBot(token="test", email_address="test@example.com")
        bot._is_running = True
        bot._handle_message = AsyncMock()
        return bot

    @pytest.fixture
    def poll(self, inbox, bot):
        """Poll the inbox once and return the subjects the bot handled."""

        async def _poll():
            bot._handle_message.reset_mock()
            with patch("praisonai_bot.bots.email.imaplib.IMAP4_SSL", return_value=inbox):
                await bot._check_new_emails()
            return [
                call.args[0].metadata["subject"]
                for call in bot._handle_message.await_args_list
            ]

        return _poll

    async def test_new_email_after_an_older_one_was_deleted(self, inbox, poll):
        """The new email takes the sequence number of an email already handled."""
        inbox.deliver("first")
        inbox.deliver("second")
        assert await poll() == ["first", "second"]

        inbox.remove("first")
        inbox.deliver("third")
        assert await poll() == ["third"]

    async def test_every_email_archived_after_its_answer(self, inbox, poll):
        """An inbox that is kept empty still gets every new email handled."""
        for subject in ("first", "second", "third"):
            inbox.deliver(subject)
            assert await poll() == [subject]
            inbox.remove(subject)

    async def test_handled_email_marked_unread_is_not_handled_again(self, inbox, poll):
        """A handled email is skipped even if its number changed since."""
        inbox.deliver("first")
        inbox.deliver("second")
        assert await poll() == ["first", "second"]

        inbox.remove("first")
        inbox.messages[0]["seen"] = False
        assert await poll() == []

    async def test_uids_reused_with_a_new_uidvalidity(self, inbox, poll):
        """A new UIDVALIDITY means that the old UIDs name other emails now."""
        inbox.deliver("first")
        assert await poll() == ["first"]

        inbox.remove("first")
        inbox.uid_validity = b"2"
        inbox.next_uid = 1
        inbox.deliver("second")
        assert await poll() == ["second"]

    async def test_archived_uids_are_pruned_but_retained_mail_stays_deduplicated(
        self, inbox, poll, bot,
    ):
        inbox.deliver("kept")
        assert await poll() == ["kept"]

        for i in range(256):
            subject = f"archived-{i}"
            inbox.deliver(subject)
            assert await poll() == [subject]
            inbox.remove(subject)

        assert len(bot._processed_uids) < 256
        inbox.messages[0]["seen"] = False
        assert await poll() == []
        inbox.deliver("new")
        assert await poll() == ["new"]

    async def test_uidvalidity_change_discards_prior_generation(self, inbox, poll, bot):
        inbox.deliver("old")
        assert await poll() == ["old"]

        inbox.remove("old")
        inbox.uid_validity = b"2"
        inbox.next_uid = 1
        inbox.deliver("new")
        assert await poll() == ["new"]
        assert len(bot._processed_uids) == 1

    async def test_failed_prune_keeps_deduplication_and_still_polls(self, inbox, poll):
        inbox.deliver("kept")
        assert await poll() == ["kept"]
        for subject in ("archived-one", "archived-two", "archived-three", "archived-four"):
            inbox.deliver(subject)
            assert await poll() == [subject]
            inbox.remove(subject)

        inbox.messages[0]["seen"] = False
        inbox.deliver("new")
        original_search = inbox._search

        def search(by_uid, criteria="UNSEEN"):
            if criteria == "ALL":
                return "NO", [None]
            return original_search(by_uid, criteria)

        with (
            patch("praisonai_bot.bots.email._MIN_UIDS_BEFORE_PRUNE", 1),
            patch.object(inbox, "_search", side_effect=search) as search_mock,
        ):
            assert await poll() == ["new"]
        search_mock.assert_any_call(by_uid=True, criteria="ALL")
