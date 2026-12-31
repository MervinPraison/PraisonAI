"""jira_watch_issue with a since_timestamp that has no UTC offset."""

import warnings
from unittest.mock import MagicMock, patch

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from praisonaiagents.tools import jira_tools


def _issue(updated):
    issue = MagicMock()
    issue.fields.updated = updated
    issue.fields.status.name = "In Progress"
    issue.fields.summary = "Fix login"
    issue.fields.assignee = None
    issue.fields.priority = None
    issue.changelog.histories = []
    return issue


def _watch(since, updated="2024-01-02T15:30:00.000+0000"):
    conn = MagicMock()
    conn.issue.return_value = _issue(updated)
    conn.comments.return_value = []
    with patch.object(jira_tools, "_get_jira_connection", return_value=conn):
        return jira_tools.jira_watch_issue(
            "PROJ-1", "https://example.atlassian.net", since_timestamp=since
        )


def test_naive_since_timestamp_detects_change():
    result = _watch("2024-01-01T00:00:00")
    assert "changes detected since 2024-01-01T00:00:00" in result
    assert "Error" not in result


def test_naive_since_timestamp_after_update_reports_no_change():
    result = _watch("2024-01-03T00:00:00")
    assert result == "No changes detected in JIRA issue PROJ-1 since 2024-01-03T00:00:00"


def test_naive_timestamp_is_read_as_utc():
    parsed = jira_tools._parse_timestamp("2024-01-02T15:30:00")
    assert parsed == jira_tools._parse_timestamp("2024-01-02T15:30:00Z")
