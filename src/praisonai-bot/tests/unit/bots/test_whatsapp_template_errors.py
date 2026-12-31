"""A template that Meta refuses is raised, not reported as sent."""
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonai_bot.bots import whatsapp


def _bot(answer):
    response = MagicMock(json=AsyncMock(return_value=answer))
    context = MagicMock(__aenter__=AsyncMock(return_value=response), __aexit__=AsyncMock(return_value=False))
    bot = whatsapp.WhatsAppBot(token="t", phone_number_id="1")
    bot._http_session = MagicMock(post=MagicMock(return_value=context))
    return bot


def test_a_refused_template_raises():
    pytest.importorskip("aiohttp")
    with pytest.raises(RuntimeError, match="not approved"):
        asyncio.run(_bot({"error": {"message": "not approved"}}).send_template("1555", "greeting"))


def test_the_old_name_of_the_api_base_is_there():
    assert whatsapp.GRAPH_API_BASE == whatsapp.graph_api_base(whatsapp.GRAPH_API_VERSION)
