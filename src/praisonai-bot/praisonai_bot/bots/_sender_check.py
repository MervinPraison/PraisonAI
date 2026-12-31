"""Check who sent an email, from the ``Authentication-Results`` of the user's own mail server.

The ``From`` line is text that the sender writes. The receiving mail server
checks SPF, DKIM and DMARC and puts the result on top of the message
(RFC 8601). Only the first header of the named server counts: later ones may
have come with the message.
"""

from __future__ import annotations

import email.message
import email.utils
import re
from typing import Dict, List, Tuple

_Result = Tuple[str, str, Dict[str, str]]
_TOKEN = re.compile(r'([;=])|((?:"(?:[^"\\]|\\.)*"|[^\s;="])+)')


def _without_comments(value: str) -> str:
    out: List[str] = []
    depth, quoted, skip = 0, False, False
    for char in value:
        if skip:
            skip = False
        elif char == "\\":
            skip = True
        elif char == '"' and not depth:
            quoted = not quoted
        elif char == "(" and not quoted:
            depth += 1
        elif char == ")" and depth:
            depth -= 1
            out.append(" ")
            continue
        if not depth:
            out.append(char)
    return "".join(out)


def _parse(value: str) -> Tuple[str, List[_Result]]:
    """The server name and its ``(method, result, properties)`` entries."""
    parts: List[List[Tuple[str, bool]]] = [[]]
    for match in _TOKEN.finditer(_without_comments(value)):
        sign, word = match.groups()
        if sign == ";":
            parts.append([])
        else:
            parts[-1].append((sign or word, sign == "="))
    server = parts[0][0][0].strip('"').lower() if parts[0] else ""
    results: List[_Result] = []
    for part in parts[1:]:
        pairs = [
            (part[i - 1][0].lower(), part[i + 1][0].lower())
            for i in range(1, len(part) - 1)
            if part[i][1]
        ]
        if pairs:
            (method, result), *properties = pairs
            results.append((method.split("/")[0], result, dict(reversed(properties))))
    return server, results


def _domain(address: str) -> str:
    return address.rpartition("@")[2].strip(' .<>"').lower()


def _covers(domain: str, sender_domain: str) -> bool:
    """A domain speaks for itself and for the names below it."""
    return bool(domain) and (sender_domain == domain or sender_domain.endswith("." + domain))


def sender_problem(message: email.message.Message, server: str) -> str:
    """Why the sender of *message* is not confirmed by *server*, or ``""`` if it is."""
    senders = email.utils.getaddresses(message.get_all("From", []))
    if len(message.get_all("From", [])) != 1 or len(senders) != 1:
        return "it does not have exactly one sender"
    sender = _domain(senders[0][1])
    if not sender or "@" not in senders[0][1]:
        return "its sender has no domain"

    server = server.strip().rstrip(".").lower()
    for header in message.get_all("Authentication-Results", []):
        name, results = _parse(str(header))
        if name.rstrip(".") == server:
            break
    else:
        return f"it has no Authentication-Results from {server}"

    dmarc = [(r, p.get("header.from", sender)) for m, r, p in results if m == "dmarc"]
    if any(result == "fail" or result.endswith("error") for result, _ in dmarc):
        return "DMARC did not pass"
    if any(result == "pass" for result, _ in dmarc):
        if all(result == "pass" and _domain(name) == sender for result, name in dmarc):
            return ""
        return "DMARC passed for another domain"

    for method, result, props in results:
        if result != "pass":
            continue
        if method == "dkim":
            domain = props.get("header.d") or props.get("header.i", "")
        elif method == "spf":
            domain = props.get("smtp.mailfrom", "")
        else:
            continue
        if _covers(_domain(domain), sender):
            return ""
    return "neither DMARC, DKIM nor SPF passed for its domain"
