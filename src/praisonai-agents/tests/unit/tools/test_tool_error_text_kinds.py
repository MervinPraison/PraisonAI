"""Which error texts make the agent run a tool again."""
import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import ToolConfig
from praisonaiagents.tools.retry import RetryPolicy

FINAL = [
    "Payment declined: corporate spending limit reached",
    "Accurate count is not possible: size limit",
    "Printer is disconnected",
    "SMS sent, but the network fee could not be booked",
    "Agent 'x' not found on Joy Trust Network",
    "No account is connected to this user",
    "Connected account has no permission",
    "Payment declined",
]

RETRIED = {
    "rate_limit": [
        "Rate limit reached for gpt-4o in organization org-x on tokens per min (TPM): Limit 30000",
        "RateLimitError: slow down",
        "RATE_LIMIT_ERROR",
        "rate limited",
        "rate-limiting is active",
        "API rate limit exceeded for user ID 1",
        "Request rate is over the limit",
        "429 Client Error: Too Many Requests for url: https://x",
    ],
    "connection_error": [
        # requests and urllib3
        "HTTPConnectionPool(host='x', port=9): Max retries exceeded with url: / (Caused by "
        "NewConnectionError('<x>: Failed to establish a new connection: [Errno 111] Connection refused'))",
        "('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))",
        "('Connection aborted.', ConnectionResetError(104, 'Connection reset by peer'))",
        "Connection broken: IncompleteRead(0 bytes read)",
        # httpx
        "All connection attempts failed",
        "Server disconnected without sending a response.",
        # aiohttp
        "Cannot connect to host x:443 ssl:default [Connect call failed ('127.0.0.1', 443)]",
        # openai
        "Connection error.",
        # databases, operating systems
        "Could not connect to MongoDB",
        "connection to server at \"127.0.0.1\", port 5432 failed: Connection refused",
        "server closed the connection unexpectedly",
        "Lost connection to MySQL server during query",
        "Can't connect to MySQL server on 'x'",
        "[Errno 101] Network is unreachable",
        "[WinError 10061] No connection could be made because the target machine actively refused it",
        "Network error",
        "network down",
        "CONNECTION_ERROR",
    ],
    "timeout": [
        "HTTPConnectionPool(host='x', port=9): Read timed out. (read timeout=5)",
        "Connection timeout to host x",
        "Request timed out.",
    ],
}


def runs(text, mode, raised):
    count = []

    def send(to: str) -> dict:
        """Send something."""
        count.append(to)
        if raised:
            raise RuntimeError(text)
        return {"error": text}

    policy = RetryPolicy(max_attempts=2, initial_delay_ms=1, max_delay_ms=1, jitter=False)
    agent = Agent(instructions="x", tools=[send], tool_config=ToolConfig(retry_policy=policy))
    if mode == "sync":
        result = agent.execute_tool("send", {"to": "x"})
    else:
        result = asyncio.run(agent.execute_tool_async("send", {"to": "x"}))
    assert text in str(result)
    return len(count)


@pytest.mark.parametrize("raised", [False, True], ids=["returned", "raised"])
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("text", FINAL)
def test_an_ordinary_failure_runs_once(text, mode, raised):
    assert runs(text, mode, raised) == 1


@pytest.mark.parametrize("kind, text", [(kind, text) for kind, texts in RETRIED.items() for text in texts])
def test_real_temporary_errors_keep_their_kind(kind, text):
    agent = Agent(instructions="x")
    assert agent._classify_error_type({"error": text}, None) == kind
    assert agent._classify_error_type(None, RuntimeError(text)) == kind


@pytest.mark.parametrize("raised", [False, True], ids=["returned", "raised"])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_temporary_failure_is_still_run_again(mode, raised):
    assert runs("Connection refused", mode, raised) == 2


def test_the_name_of_the_exception_still_counts():
    agent = Agent(instructions="x")
    assert agent._classify_error_type(None, ConnectionError("boom")) == "connection_error"
    assert agent._classify_error_type(None, TimeoutError("boom")) == "timeout"
