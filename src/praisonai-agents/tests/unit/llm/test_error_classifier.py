"""
Tests for error classification functionality.

Tests error categorization, retry logic, and delay calculation.
"""

import pytest

from praisonaiagents.errors import LLMError
from praisonaiagents.llm.error_classifier import (
    ErrorCategory, classify_error, classify_llm_error, should_retry, get_retry_delay,
    extract_retry_after, get_error_context
)


def test_structured_rate_limit_category_still_drives_retry():
    error = LLMError("Model failure", error_category="rate_limit", run_id="fixed")
    classification = classify_llm_error(error, provider="openai", model="gpt-4o-mini")
    assert classification.error_category == "rate_limit"
    assert classification.is_retryable is True


class TestErrorClassification:
    
    def test_rate_limit_errors(self):
        """Test classification of rate limit errors."""
        test_cases = [
            Exception("Rate limit exceeded"),
            Exception("HTTP 429: Too many requests"),
            Exception("resource_exhausted: Quota exceeded"),
            Exception("tokens per minute limit reached"),
            Exception("RateLimitError: concurrent requests"),
        ]
        
        for error in test_cases:
            category = classify_error(error)
            assert category == ErrorCategory.RATE_LIMIT
            assert should_retry(category) is True
    
    def test_context_limit_errors(self):
        """Test classification of context length errors."""
        test_cases = [
            Exception("Context length 8192 exceeded"),
            Exception("maximum context window reached"),
            Exception("token limit exceeded"),
            Exception("input too long"),
            Exception("HTTP 413: Payload too large"),
            Exception("sequence too long for model"),
        ]
        
        for error in test_cases:
            category = classify_error(error)
            assert category == ErrorCategory.CONTEXT_LIMIT
            assert should_retry(category) is True
    
    def test_auth_errors(self):
        """Test classification of authentication errors.""" 
        test_cases = [
            Exception("Invalid API key"),
            Exception("HTTP 401: Unauthorized"),
            Exception("HTTP 403: Forbidden"),
            Exception("authentication failed"),
            Exception("permission denied"), 
            Exception("access denied"),
            Exception("invalid token"),
            Exception("expired token"),
        ]
        
        for error in test_cases:
            category = classify_error(error)
            assert category == ErrorCategory.AUTH
            assert should_retry(category) is False
    
    def test_invalid_request_errors(self):
        """Test classification of invalid request errors."""
        test_cases = [
            Exception("Invalid request format"),
            Exception("HTTP 400: Bad request"),
            Exception("malformed JSON"),
            Exception("invalid parameter: model"),
            Exception("unsupported model: fake-model"),
            Exception("validation error in request"),
        ]
        
        for error in test_cases:
            category = classify_error(error)
            assert category == ErrorCategory.INVALID_REQUEST
            assert should_retry(category) is False
    
    def test_transient_errors(self):
        """Test classification of transient errors."""
        test_cases = [
            Exception("Connection timeout"),
            Exception("HTTP 500: Internal server error"),
            Exception("HTTP 502: Bad gateway"),
            Exception("HTTP 503: Service unavailable"),
            Exception("HTTP 504: Gateway timeout"),
            Exception("network error"),
            Exception("temporary unavailable"),
            Exception("server overload"),
        ]
        
        for error in test_cases:
            category = classify_error(error)
            assert category == ErrorCategory.TRANSIENT
            assert should_retry(category) is True
    
    def test_unknown_errors(self):
        """Test that unknown errors are classified as permanent."""
        test_cases = [
            Exception("Some unknown error"),
            Exception("Custom application error"),
            ValueError("Invalid value"),
        ]
        
        for error in test_cases:
            category = classify_error(error)
            assert category == ErrorCategory.PERMANENT
            assert should_retry(category) is False


class TestTypeAndCodeClassification:
    """Classification by exception type / status code (not message substrings)."""

    def test_status_code_rate_limit_without_keyword(self):
        """A 429 with a message lacking the word 'rate' is still RATE_LIMIT."""
        class _ProviderError(Exception):
            status_code = 429

        error = _ProviderError("Quota temporarily unavailable, slow down")
        assert classify_error(error) == ErrorCategory.RATE_LIMIT

    def test_status_code_auth(self):
        class _ProviderError(Exception):
            status_code = 401
        assert classify_error(_ProviderError("no descriptive text")) == ErrorCategory.AUTH

    def test_status_code_from_response_object(self):
        class _Response:
            status_code = 503
        class _ProviderError(Exception):
            response = _Response()
        assert classify_error(_ProviderError("upstream hiccup")) == ErrorCategory.TRANSIENT

    def test_status_code_413_context_limit(self):
        class _ProviderError(Exception):
            status_code = 413
        assert classify_error(_ProviderError("payload rejected")) == ErrorCategory.CONTEXT_LIMIT

    def test_exception_class_name_rate_limit(self):
        """Provider SDK class name is matched even without a status code."""
        class RateLimitError(Exception):
            pass
        assert classify_error(RateLimitError("slow down please")) == ErrorCategory.RATE_LIMIT

    def test_exception_subclass_via_mro(self):
        class AuthenticationError(Exception):
            pass
        class ProviderAuthError(AuthenticationError):
            pass
        assert classify_error(ProviderAuthError("nope")) == ErrorCategory.AUTH

    def test_stdlib_timeout_error_is_transient(self):
        assert classify_error(TimeoutError("op timed out")) == ErrorCategory.TRANSIENT

    def test_stdlib_connection_error_is_transient(self):
        assert classify_error(ConnectionError("reset by peer")) == ErrorCategory.TRANSIENT

    def test_message_fallback_still_works(self):
        """Plain exceptions with no type/code still classify by message."""
        assert classify_error(Exception("Rate limit exceeded")) == ErrorCategory.RATE_LIMIT

    def test_string_code_is_ignored(self):
        """A non-numeric ``code`` attribute must not break classification."""
        class _ProviderError(Exception):
            code = "insufficient_quota"
        # No numeric status/type match -> falls through to message (unknown -> PERMANENT)
        assert classify_error(_ProviderError("something opaque")) == ErrorCategory.PERMANENT

    def test_status_400_context_overflow_refined(self):
        """A 400 whose message signals context overflow must be CONTEXT_LIMIT.

        Some providers (e.g. OpenAI) return ``context_length_exceeded`` as an
        HTTP 400; classifying it as INVALID_REQUEST would skip context
        compression, so the message must refine the broad status code.
        """
        class _ProviderError(Exception):
            status_code = 400
        error = _ProviderError("This model's maximum context length is 8192 tokens")
        assert classify_error(error) == ErrorCategory.CONTEXT_LIMIT

    def test_status_400_auth_refined(self):
        """A 400 whose message signals an auth failure must be AUTH, not retried."""
        class _ProviderError(Exception):
            status_code = 400
        error = _ProviderError("invalid api key provided")
        assert classify_error(error) == ErrorCategory.AUTH

    def test_status_400_plain_stays_invalid_request(self):
        """A generic 400 with no specific signal stays INVALID_REQUEST."""
        class _ProviderError(Exception):
            status_code = 400
        assert classify_error(_ProviderError("bad request body")) == ErrorCategory.INVALID_REQUEST

    def test_budget_exceeded_is_permanent(self):
        """Budget exhaustion is a billing state and must not be retried."""
        class BudgetExceededError(Exception):
            pass
        category = classify_error(BudgetExceededError("Budget has been exceeded"))
        assert category == ErrorCategory.PERMANENT
        assert should_retry(category) is False


class TestStructuredRetryAfter:
    """Retry-After extraction from structured headers/attributes."""

    def test_retry_after_from_response_headers(self):
        class _Response:
            headers = {"retry-after": "42"}
        class _ProviderError(Exception):
            response = _Response()
        assert extract_retry_after(_ProviderError("rate limited")) == 42.0

    def test_retry_after_from_error_headers(self):
        class _ProviderError(Exception):
            headers = {"Retry-After": "15"}
        assert extract_retry_after(_ProviderError("rate limited")) == 15.0

    def test_retry_after_attribute(self):
        class _ProviderError(Exception):
            retry_after = 7
        assert extract_retry_after(_ProviderError("rate limited")) == 7.0

    def test_structured_header_capped(self):
        class _Response:
            headers = {"retry-after": "9999"}
        class _ProviderError(Exception):
            response = _Response()
        assert extract_retry_after(_ProviderError("rate limited")) == 300.0

    def test_http_date_header_falls_back_to_message(self):
        """A non-numeric Retry-After (HTTP-date) falls back to message parsing."""
        class _Response:
            headers = {"retry-after": "Wed, 21 Oct 2025 07:28:00 GMT"}
        class _ProviderError(Exception):
            response = _Response()
        # No numeric header, no message pattern -> None
        assert extract_retry_after(_ProviderError("please slow down")) is None

    def test_nan_header_is_ignored(self):
        """A ``nan`` Retry-After header must not poison the delay (issue #5424)."""
        class _ProviderError(Exception):
            headers = {"retry-after": "nan"}
        # No usable header, no message pattern -> None (not NaN)
        assert extract_retry_after(_ProviderError("rate limited")) is None

    def test_infinite_header_is_ignored(self):
        class _ProviderError(Exception):
            headers = {"retry-after": "inf"}
        assert extract_retry_after(_ProviderError("rate limited")) is None

    def test_negative_header_is_ignored(self):
        class _ProviderError(Exception):
            headers = {"retry-after": "-5"}
        assert extract_retry_after(_ProviderError("rate limited")) is None

    def test_zero_header_is_preserved(self):
        class _ProviderError(Exception):
            headers = {"retry-after": "0"}
        assert extract_retry_after(_ProviderError("rate limited")) == 0.0

    def test_fractional_header_is_preserved(self):
        class _ProviderError(Exception):
            headers = {"retry-after": "1.5"}
        assert extract_retry_after(_ProviderError("rate limited")) == 1.5

    def test_invalid_header_falls_through_to_message(self):
        """An invalid high-priority header must not suppress a valid message delay."""
        class _ProviderError(Exception):
            headers = {"retry-after": "nan"}
        assert extract_retry_after(_ProviderError("retry after 30 seconds")) == 30.0

    def test_nan_attribute_is_ignored(self):
        import math as _math
        class _ProviderError(Exception):
            retry_after = _math.nan
        assert extract_retry_after(_ProviderError("rate limited")) is None

    def test_infinite_attribute_is_ignored(self):
        import math as _math
        class _ProviderError(Exception):
            retry_after = _math.inf
        assert extract_retry_after(_ProviderError("rate limited")) is None

    def test_negative_attribute_is_ignored(self):
        class _ProviderError(Exception):
            retry_after = -3.0
        assert extract_retry_after(_ProviderError("rate limited")) is None

    def test_invalid_attribute_falls_through_to_message(self):
        import math as _math
        class _ProviderError(Exception):
            retry_after = _math.nan
        assert extract_retry_after(_ProviderError("retry after 12 seconds")) == 12.0

    def test_negative_message_hint_is_ignored(self):
        """An echoed negative Retry-After in the message must not become a
        positive delay that would park a scheduler hold (issue #5424)."""
        assert extract_retry_after(Exception("retry after -3600 seconds")) is None
        assert extract_retry_after(Exception("Retry-After: -60")) is None
        assert extract_retry_after(Exception("wait -120 seconds")) is None
        assert extract_retry_after(Exception("-90 second cooldown")) is None

    def test_invalid_hints_fall_through_to_valid_message_delay(self):
        """A negative header + echoed negative seconds yields no delay; a later
        positive number is not spuriously fabricated."""
        class _ProviderError(Exception):
            headers = {"retry-after": "-5"}
        assert extract_retry_after(_ProviderError("retry after -3600 seconds")) is None

    def test_loose_intervening_word_phrasing_is_not_misread(self):
        """Phrasings with words between the number and "second" are intentionally
        NOT honoured: a greedy match would otherwise read a status code (e.g. the
        ``429`` in "429 Too Many Requests retry in 30 more seconds") as the delay
        and park the job far past the real reset window. Such messages fall
        through to None rather than producing a bogus positive delay."""
        assert extract_retry_after(Exception("retry in 30 more seconds")) is None
        assert (
            extract_retry_after(
                Exception("429 Too Many Requests retry in 30 more seconds")
            )
            is None
        )

    def test_fractional_message_second_delay_preserved(self):
        """A fractional "N second" message delay is preserved, not truncated."""
        assert extract_retry_after(Exception("cool down 2.5 seconds")) == 2.5

    def test_later_valid_hint_not_shadowed_by_earlier_negative(self):
        """An earlier echoed negative hint must not shadow a later valid one in
        the same message (regression: re.search only saw the first match)."""
        assert extract_retry_after(
            Exception("retry after -5 seconds; retry after 30 seconds")
        ) == 30.0


class TestRetryLogic:
    
    def test_retry_delays(self):
        """Test retry delay ranges for different categories.

        After issue #1553, RATE_LIMIT and TRANSIENT use equal-jitter to prevent
        thundering-herd retry storms across multi-agent workflows. Delays are
        bounded in [base_delay, exp_max] rather than deterministic.
        """
        # Rate limit delays (exponential factor 3, jittered floor=base_delay=1.0)
        assert 1.0 <= get_retry_delay(ErrorCategory.RATE_LIMIT, attempt=1) <= 3.0
        assert 1.0 <= get_retry_delay(ErrorCategory.RATE_LIMIT, attempt=2) <= 9.0
        assert 1.0 <= get_retry_delay(ErrorCategory.RATE_LIMIT, attempt=3) <= 27.0

        # Context limit delays remain deterministic (no contention concern)
        assert get_retry_delay(ErrorCategory.CONTEXT_LIMIT, attempt=1) == 0.5
        assert get_retry_delay(ErrorCategory.CONTEXT_LIMIT, attempt=2) == 0.5

        # Transient delays (exponential factor 2, jittered floor=base_delay=1.0)
        assert 1.0 <= get_retry_delay(ErrorCategory.TRANSIENT, attempt=1) <= 2.0
        assert 1.0 <= get_retry_delay(ErrorCategory.TRANSIENT, attempt=2) <= 4.0
        assert 1.0 <= get_retry_delay(ErrorCategory.TRANSIENT, attempt=3) <= 8.0

        # No retry for permanent errors
        assert get_retry_delay(ErrorCategory.AUTH, attempt=1) == 0
        assert get_retry_delay(ErrorCategory.INVALID_REQUEST, attempt=1) == 0
        assert get_retry_delay(ErrorCategory.PERMANENT, attempt=1) == 0

    def test_retry_delay_caps(self):
        """Test that jittered retry delays remain within their respective caps."""
        # Rate limit cap at 60 seconds (jittered floor=base_delay=1.0)
        assert 1.0 <= get_retry_delay(ErrorCategory.RATE_LIMIT, attempt=10) <= 60.0

        # Transient cap at 30 seconds (jittered floor=base_delay=1.0)
        assert 1.0 <= get_retry_delay(ErrorCategory.TRANSIENT, attempt=10) <= 30.0

    def test_base_delay_scaling(self):
        """Test custom base delay scaling — base_delay sets the jitter floor."""
        assert 2.0 <= get_retry_delay(ErrorCategory.TRANSIENT, attempt=1, base_delay=2.0) <= 4.0
        assert 2.0 <= get_retry_delay(ErrorCategory.RATE_LIMIT, attempt=1, base_delay=2.0) <= 6.0


class TestRetryAfterExtraction:
    
    def test_retry_after_patterns(self):
        """Test extraction of Retry-After values from errors."""
        test_cases = [
            (Exception("retry after 30 seconds"), 30.0),
            (Exception("Retry-After: 60"), 60.0), 
            (Exception("retry: 45"), 45.0),
            (Exception("wait 120 seconds"), 120.0),
            (Exception("Rate limited. 90 second cooldown"), 90.0),
        ]
        
        for error, expected in test_cases:
            delay = extract_retry_after(error)
            assert delay == expected
    
    def test_retry_after_cap(self):
        """Test that retry-after values are capped."""
        error = Exception("retry after 600 seconds")  # 10 minutes
        delay = extract_retry_after(error)
        assert delay == 300.0  # Capped at 5 minutes
    
    def test_no_retry_after(self):
        """Test handling when no retry-after is found."""
        error = Exception("Generic error message")
        delay = extract_retry_after(error)
        assert delay is None


class TestErrorContext:
    
    def test_basic_context(self):
        """Test basic error context extraction."""
        error = ValueError("Invalid input")
        context = get_error_context(error)
        
        assert context["error_type"] == "ValueError"
        assert context["category"] == ErrorCategory.PERMANENT.value
        assert context["should_retry"] == "False"
        assert "Invalid input" in context["message"]
    
    def test_rate_limit_context(self):
        """Test rate limit specific context."""
        error = Exception("Rate limit. Retry after 30 seconds")
        context = get_error_context(error)
        
        assert context["category"] == ErrorCategory.RATE_LIMIT.value
        assert context["should_retry"] == "True"
        assert "retry_after" in context
        assert context["retry_after"] == "30.0"
    
    def test_context_limit_context(self):
        """Test context limit specific context."""
        error = Exception("Context length exceeded")
        context = get_error_context(error)
        
        assert context["category"] == ErrorCategory.CONTEXT_LIMIT.value
        assert "suggestion" in context
        assert "compression" in context["suggestion"].lower()
    
    def test_auth_context(self):
        """Test auth error specific context."""
        error = Exception("Invalid API key")
        context = get_error_context(error)
        
        assert context["category"] == ErrorCategory.AUTH.value
        assert "suggestion" in context
        assert "api key" in context["suggestion"].lower()
    
    def test_long_message_truncation(self):
        """Test that long error messages are truncated."""
        long_message = "x" * 1000
        error = Exception(long_message)
        context = get_error_context(error)
        
        assert len(context["message"]) <= 500


class TestBackwardCompatibility:
    
    def test_rate_limit_backward_compat(self):
        """Test that existing rate limit patterns still work."""
        # These should match the patterns that were in _is_rate_limit_error
        test_cases = [
            Exception("429"),
            Exception("rate limit"),
            Exception("ratelimit"),
            Exception("too many request"),
            Exception("resource_exhausted"),
            Exception("quota exceeded"),
            Exception("tokens per minute"),
        ]
        
        for error in test_cases:
            category = classify_error(error)
            assert category == ErrorCategory.RATE_LIMIT
            
        # Test with existing _is_rate_limit_error logic (if available)
        try:
            from praisonaiagents.llm.llm import LLM
            llm = LLM(model="fake")
            
            for error in test_cases:
                # Both should agree on rate limit errors
                is_rate_limit = llm._is_rate_limit_error(error)
                is_classified_rate_limit = classify_error(error) == ErrorCategory.RATE_LIMIT
                assert is_rate_limit == is_classified_rate_limit
                
        except (ImportError, AttributeError):
            # Skip backward compatibility test if LLM not available
            pass


class TestReplaySafety:
    """Replay-safety gate: distinguish pre- vs post-dispatch transient failures."""

    def test_post_dispatch_failures_are_replay_unsafe(self):
        """Read timeouts / connection resets happen after the request was sent."""
        from praisonaiagents.llm.error_classifier import is_replay_unsafe

        class ReadTimeout(Exception):
            pass

        class RemoteProtocolError(Exception):
            pass

        unsafe = [
            ReadTimeout("The read operation timed out"),
            RemoteProtocolError("peer closed connection"),
            ConnectionResetError("Connection reset by peer"),
            Exception("Request read timed out"),
            Exception("Response ended prematurely"),
            Exception("server disconnected"),
        ]
        for error in unsafe:
            assert is_replay_unsafe(error) is True, error

    def test_pre_dispatch_failures_are_replay_safe(self):
        """DNS / connect / TLS failures provably never reached the provider."""
        import socket
        import ssl
        from praisonaiagents.llm.error_classifier import is_replay_unsafe

        class ConnectTimeout(Exception):
            pass

        safe = [
            ConnectTimeout("connect timed out"),
            ConnectionRefusedError("Connection refused"),
            socket.gaierror("Name or service not known"),
            ssl.SSLError("handshake failure"),
            Exception("failed to resolve host"),
            Exception("connection refused"),
        ]
        for error in safe:
            assert is_replay_unsafe(error) is False, error

    def test_ambiguous_transient_defaults_to_safe(self):
        """A plain 5xx with no post-dispatch signal preserves auto-retry."""
        from praisonaiagents.llm.error_classifier import is_replay_unsafe

        assert is_replay_unsafe(Exception("500 internal server error")) is False
        assert is_replay_unsafe(Exception("service unavailable")) is False

    def test_side_effecting_turn_blocks_post_dispatch_retry(self):
        """resolve_failover_decision surfaces a post-dispatch failure on a tool turn."""
        from praisonaiagents.llm.llm import LLM

        class ReadTimeout(Exception):
            pass

        llm = LLM(model="fake")
        error = ReadTimeout("The read operation timed out")

        decision = llm.resolve_failover_decision(
            error,
            {"attempt": 1, "max_retries": 3, "side_effecting": True},
        )
        assert decision.is_retryable is False
        assert decision.action == "surface_error"
        assert decision.reason == "provider_outcome_unknown"

    def test_side_effect_free_turn_still_retries_post_dispatch(self):
        """A tool-less turn may still auto-retry a post-dispatch failure."""
        from praisonaiagents.llm.llm import LLM

        class ReadTimeout(Exception):
            pass

        llm = LLM(model="fake")
        error = ReadTimeout("The read operation timed out")

        decision = llm.resolve_failover_decision(
            error,
            {"attempt": 1, "max_retries": 3, "side_effecting": False},
        )
        assert decision.is_retryable is True
        assert decision.action == "retry"

    def test_pre_dispatch_failure_retries_even_on_side_effecting_turn(self):
        """A connect timeout is safe to replay regardless of tools."""
        from praisonaiagents.llm.llm import LLM

        class ConnectTimeout(Exception):
            pass

        llm = LLM(model="fake")
        error = ConnectTimeout("connect timed out")

        decision = llm.resolve_failover_decision(
            error,
            {"attempt": 1, "max_retries": 3, "side_effecting": True},
        )
        assert decision.is_retryable is True
        assert decision.action == "retry"

    def test_unknown_kind_post_dispatch_failures_are_gated_on_tool_turn(self):
        """Post-dispatch failures that classify_error_kind maps to "unknown"
        (connection reset, protocol error, incomplete/chunked read) must still
        be blocked on a side-effecting turn — the gate is not limited to the
        overloaded/idle_timeout branch. Regression for the replay-safety hole.
        """
        from praisonaiagents.llm.llm import LLM

        class ConnectionResetError_(Exception):
            pass

        class RemoteProtocolError(Exception):
            pass

        class ChunkedEncodingError(Exception):
            pass

        class IncompleteRead(Exception):
            pass

        llm = LLM(model="fake")
        # Bare messages with no "timeout"/"overloaded"/"503" substring →
        # classify_error_kind() returns "unknown".
        unknown_post_dispatch = [
            ConnectionResetError_("Connection reset by peer"),
            RemoteProtocolError("peer closed connection"),
            ChunkedEncodingError("Response ended prematurely"),
            IncompleteRead("incomplete read"),
        ]
        for error in unknown_post_dispatch:
            assert llm.classify_error_kind(error) == "unknown", error
            decision = llm.resolve_failover_decision(
                error,
                {"attempt": 1, "max_retries": 3, "side_effecting": True},
            )
            assert decision.is_retryable is False, error
            assert decision.action == "surface_error", error
            assert decision.reason == "provider_outcome_unknown", error

    def test_unknown_kind_post_dispatch_still_retries_without_tools(self):
        """The same post-dispatch failures may auto-retry on a tool-less turn."""
        from praisonaiagents.llm.llm import LLM

        class ConnectionResetError_(Exception):
            pass

        llm = LLM(model="fake")
        error = ConnectionResetError_("Connection reset by peer")

        decision = llm.resolve_failover_decision(
            error,
            {"attempt": 1, "max_retries": 3, "side_effecting": False},
        )
        assert decision.is_retryable is True
        assert decision.action == "retry"


class TestReplaySafetyTlsLabels:
    """A TLS/SSL label must not mask a post-dispatch read/reset signal.

    Regression for #5441: generic "tls"/"ssl" message matching and the stdlib
    ``ssl.SSLError`` class were previously treated as proof of a pre-dispatch
    failure, hiding a post-dispatch read timeout / connection reset.
    """

    def test_generic_tls_label_with_read_timeout_is_unsafe(self):
        """A generic TLS label carrying a read-timeout signal is post-dispatch."""
        from praisonaiagents.llm.error_classifier import is_replay_unsafe

        assert is_replay_unsafe(Exception("TLS transport: read timeout")) is True

    def test_sslerror_with_connection_reset_is_unsafe(self):
        """ssl.SSLError raised mid-response (reset by peer) is post-dispatch."""
        import ssl
        from praisonaiagents.llm.error_classifier import is_replay_unsafe

        assert is_replay_unsafe(ssl.SSLError("SSL connection reset by peer")) is True

    def test_sslerror_handshake_remains_safe(self):
        """An explicit TLS handshake failure provably never reached dispatch."""
        import ssl
        from praisonaiagents.llm.error_classifier import is_replay_unsafe

        assert is_replay_unsafe(ssl.SSLError("TLS handshake failed")) is False

    def test_certificate_verification_failure_remains_safe(self):
        """Certificate verification fails before any request is dispatched."""
        import ssl
        from praisonaiagents.llm.error_classifier import is_replay_unsafe

        assert is_replay_unsafe(
            ssl.SSLError("certificate verify failed: unable to get local issuer")
        ) is False

    def test_connect_timeout_label_remains_safe(self):
        """An explicit connect timeout stays pre-dispatch/safe."""
        from praisonaiagents.llm.error_classifier import is_replay_unsafe

        assert is_replay_unsafe(Exception("TLS connect timed out")) is False

    def test_handshake_reset_is_pre_dispatch_safe(self):
        """A reset *during the TLS handshake* is pre-dispatch, not mid-response.

        The handshake completes before any request byte is written, so an error
        that mentions both ``reset``/``disconnect`` and ``handshake`` must be
        treated as pre-dispatch (safe to replay) — the handshake phase signal
        wins over the generic post-dispatch reset token. Regression for the
        Greptile finding on #5441.
        """
        import ssl
        from praisonaiagents.llm.error_classifier import is_replay_unsafe

        assert is_replay_unsafe(
            ssl.SSLError("connection reset by peer during TLS handshake")
        ) is False
        assert is_replay_unsafe(
            Exception("server disconnected during TLS handshake")
        ) is False

    def test_cert_verification_with_reset_text_remains_safe(self):
        """Certificate verification failures stay safe even if 'reset' appears."""
        import ssl
        from praisonaiagents.llm.error_classifier import is_replay_unsafe

        assert is_replay_unsafe(
            ssl.SSLError("certificate verify failed; connection reset")
        ) is False

    def test_mid_response_reset_without_handshake_remains_unsafe(self):
        """A reset with no handshake/cert phase signal is still post-dispatch."""
        import ssl
        from praisonaiagents.llm.error_classifier import is_replay_unsafe

        assert is_replay_unsafe(ssl.SSLError("SSL connection reset by peer")) is True

    def test_side_effecting_turn_retries_handshake_reset(self):
        """A handshake-phase reset is safe to replay even on a tool turn."""
        import ssl
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="fake")
        decision = llm.resolve_failover_decision(
            ssl.SSLError("connection reset by peer during TLS handshake"),
            {"attempt": 1, "max_retries": 3, "side_effecting": True},
        )
        assert decision.is_retryable is True
        assert decision.action == "retry"

    def test_side_effecting_turn_blocks_tls_labelled_read_timeout(self):
        """A tool turn must surface a TLS-labelled read timeout, not replay it."""
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="fake")
        decision = llm.resolve_failover_decision(
            Exception("TLS transport: read timeout"),
            {"attempt": 1, "max_retries": 3, "side_effecting": True},
        )
        assert decision.is_retryable is False
        assert decision.action == "surface_error"
        assert decision.reason == "provider_outcome_unknown"

    def test_side_effecting_turn_blocks_sslerror_connection_reset(self):
        """A tool turn must surface an SSLError reset-by-peer, not replay it."""
        import ssl
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="fake")
        decision = llm.resolve_failover_decision(
            ssl.SSLError("SSL connection reset by peer"),
            {"attempt": 1, "max_retries": 3, "side_effecting": True},
        )
        assert decision.is_retryable is False
        assert decision.action == "surface_error"
        assert decision.reason == "provider_outcome_unknown"

    def test_tool_less_turn_still_retries_tls_labelled_read_timeout(self):
        """A tool-less turn retains auto-retry for a TLS-labelled read timeout."""
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="fake")
        decision = llm.resolve_failover_decision(
            Exception("TLS transport: read timeout"),
            {"attempt": 1, "max_retries": 3, "side_effecting": False},
        )
        assert decision.is_retryable is True
        assert decision.action == "retry"

    def test_side_effecting_turn_retries_tls_handshake_failure(self):
        """A pre-dispatch handshake failure is safe to replay even with tools."""
        import ssl
        from praisonaiagents.llm.llm import LLM

        llm = LLM(model="fake")
        decision = llm.resolve_failover_decision(
            ssl.SSLError("TLS handshake failed"),
            {"attempt": 1, "max_retries": 3, "side_effecting": True},
        )
        assert decision.is_retryable is True
        assert decision.action == "retry"


class TestFallbackModelClassification:
    """Regression tests for #8044: fallback_models on 429 and model_not_found."""

    def test_rate_limit_enables_model_fallback(self):
        err = Exception("HTTP 429: Rate limit exceeded")
        err.status_code = 429  # type: ignore[attr-defined]
        res = classify_llm_error(err, provider="openai", model="gpt-4o-mini")
        assert res.error_category == "rate_limit"
        assert res.is_retryable is True
        assert res.should_fallback_model is True

    def test_model_unavailable_enables_model_fallback(self):
        class _NotFoundError(Exception):
            status_code = 404

        code_err = _NotFoundError("not found")
        code_err.code = "model_not_found"  # type: ignore[attr-defined]

        body_err = _NotFoundError("resource missing")
        body_err.body = {"error": {"code": "DeploymentNotFound"}}  # type: ignore[attr-defined]

        cases = [
            code_err,
            body_err,
            _NotFoundError("The model `gpt-5-retired` does not exist or you do not have access to it."),
            _NotFoundError("No such model: legacy-model"),
            _NotFoundError("Model foo-1 has been deprecated and is no longer available"),
        ]
        for err in cases:
            res = classify_llm_error(err, provider="openai", model="gpt-5-retired")
            assert res.error_category == "model_error"
            assert res.is_retryable is False
            assert res.should_fallback_model is True, f"Expected fallback for {err!r}"

    def test_ordinary_invalid_request_does_not_fallback(self):
        class _BadRequest(Exception):
            status_code = 400

        class _WrongEndpoint(Exception):
            status_code = 404

        cases = [
            _BadRequest("Invalid request format: malformed JSON"),
            _BadRequest("Invalid parameter: temperature must be between 0 and 2"),
            _WrongEndpoint("404 page not found"),
        ]
        for err in cases:
            res = classify_llm_error(err, provider="openai", model="gpt-4o-mini")
            assert res.error_category == "model_error"
            assert res.is_retryable is False
            assert res.should_fallback_model is False, f"Unexpected fallback for {err!r}"



class TestModelUnavailableWrappedCause:
    """Follow-up for #8386: wrapped LiteLLM errors and rate-limit boundaries."""

    def test_wrapped_provider_error_reaches_fallback(self):
        class _NotFound(Exception):
            status_code = 404

        inner = _NotFound("The model `openai/gpt-4o-mini` does not exist")
        inner.code = "model_not_found"  # type: ignore[attr-defined]
        try:
            try:
                raise inner
            except Exception as cause:
                raise RuntimeError("LLM call failed") from cause
        except RuntimeError as outer:
            res = classify_llm_error(outer, provider="openai", model="gpt-4o-mini")
        assert res.should_fallback_model is True
        assert res.error_category == "model_error"


    def test_suppressed_availability_error_does_not_override_auth(self):
        denied = RuntimeError("Invalid API key")
        denied.status_code = 403
        denied.code = "invalid_api_key"
        unavailable = RuntimeError("Model not found")
        unavailable.code = "model_not_found"
        try:
            raise unavailable
        except RuntimeError:
            try:
                raise denied from None
            except RuntimeError as error:
                result = classify_llm_error(error, provider="openai", model="gpt-4o-mini")
        assert result.error_category == "auth"
        assert result.should_rotate_credential
        assert not result.should_fallback_model

    def test_implicit_wrapper_preserves_availability(self):
        unavailable = RuntimeError("Model not found")
        unavailable.status_code = 404
        unavailable.code = "model_not_found"
        try:
            raise unavailable
        except RuntimeError:
            try:
                raise RuntimeError("LLM call failed")
            except RuntimeError as error:
                result = classify_llm_error(error, provider="openai", model="gpt-4o-mini")
        assert result.should_fallback_model

    def test_current_provider_response_has_priority_over_implicit_context(self):
        rejected = RuntimeError("Invalid parameter")
        rejected.status_code = 400
        rejected.code = "invalid_parameter"
        unavailable = RuntimeError("Model not found")
        unavailable.status_code = 404
        unavailable.code = "model_not_found"
        try:
            raise unavailable
        except RuntimeError:
            try:
                raise rejected
            except RuntimeError as error:
                result = classify_llm_error(error, provider="openai", model="gpt-4o-mini")
        assert result.error_category == "model_error"
        assert not result.should_fallback_model


@pytest.mark.parametrize("body, category", [
    ({"message": "The server had an error", "type": "server_error", "code": None}, ErrorCategory.TRANSIENT),
    ({"message": "Overloaded", "type": "overloaded_error"}, ErrorCategory.TRANSIENT),
    ({"message": "Slow down", "type": "tokens", "code": "rate_limit_exceeded"}, ErrorCategory.RATE_LIMIT),
    ({"message": "You have no credit", "type": "insufficient_quota", "code": "insufficient_quota"},
     ErrorCategory.PERMANENT),
    ({"message": "Something else", "type": "other"}, ErrorCategory.PERMANENT),
])
def test_an_error_inside_a_stream_is_classified_by_the_providers_code(body, category):
    """It has no HTTP status, because the stream itself was answered with 200."""
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    error = openai.APIError(body["message"], request=httpx.Request("POST", "http://x"), body=body)
    assert classify_error(error) is category
