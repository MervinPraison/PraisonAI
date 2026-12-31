"""Tests for IdentityResolverProtocol and InMemoryIdentityResolver.

W1 — Cross-platform identity linking. An IdentityResolver maps
``(platform, platform_user_id)`` → ``unified_user_id`` so that the same
human can be recognised across Telegram, Discord, Slack, etc.

Linking is OPT-IN. By default the resolver returns the platform-prefixed
ID unchanged (no surprises, no privacy leak).
"""

from __future__ import annotations

import pytest

from praisonaiagents.session.identity import (
    IdentityLink,
    IdentityResolverProtocol,
    InMemoryIdentityResolver,
)


class TestIdentityLink:
    def test_link_holds_platform_user_unified(self):
        link = IdentityLink(
            platform="telegram",
            platform_user_id="12345",
            unified_user_id="alice",
        )
        assert link.platform == "telegram"
        assert link.platform_user_id == "12345"
        assert link.unified_user_id == "alice"

    def test_link_is_immutable(self):
        link = IdentityLink("telegram", "12345", "alice")
        with pytest.raises((AttributeError, Exception)):
            link.unified_user_id = "bob"  # type: ignore[misc]


class TestProtocolConformance:
    def test_in_memory_satisfies_protocol(self):
        resolver = InMemoryIdentityResolver()
        assert isinstance(resolver, IdentityResolverProtocol)

    def test_protocol_has_required_methods(self):
        proto_methods = {"resolve", "link", "unlink", "links_for"}
        assert proto_methods.issubset(set(dir(IdentityResolverProtocol)))


class TestInMemoryResolverDefaults:
    def test_unlinked_returns_platform_prefixed_id(self):
        """When no link exists, return ``{platform}:{user_id}`` unchanged."""
        r = InMemoryIdentityResolver()
        assert r.resolve("telegram", "12345") == "telegram:12345"

    def test_unlinked_does_not_create_link(self):
        r = InMemoryIdentityResolver()
        r.resolve("telegram", "12345")
        assert r.links_for("telegram:12345") == []


class TestLinking:
    def test_link_two_platforms_resolves_to_same_unified(self):
        r = InMemoryIdentityResolver()
        r.link("telegram", "12345", "alice")
        r.link("discord", "snowflake-1", "alice")
        assert r.resolve("telegram", "12345") == "alice"
        assert r.resolve("discord", "snowflake-1") == "alice"

    def test_unlink_reverts_to_default(self):
        r = InMemoryIdentityResolver()
        r.link("telegram", "12345", "alice")
        r.unlink("telegram", "12345")
        assert r.resolve("telegram", "12345") == "telegram:12345"

    def test_links_for_returns_all_platforms(self):
        r = InMemoryIdentityResolver()
        r.link("telegram", "12345", "alice")
        r.link("discord", "snowflake-1", "alice")
        links = r.links_for("alice")
        assert len(links) == 2
        platforms = {link.platform for link in links}
        assert platforms == {"telegram", "discord"}

    def test_link_overwrites_previous(self):
        r = InMemoryIdentityResolver()
        r.link("telegram", "12345", "alice")
        r.link("telegram", "12345", "bob")
        assert r.resolve("telegram", "12345") == "bob"


class TestThreadSafety:
    def test_concurrent_links_dont_corrupt_state(self):
        import threading

        r = InMemoryIdentityResolver()

        def worker(i):
            r.link("telegram", f"u{i}", f"unified-{i}")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        for i in range(50):
            assert r.resolve("telegram", f"u{i}") == f"unified-{i}"


class TestFileIdentityResolver:
    def test_persists_across_instances(self, tmp_path):
        from praisonaiagents.session.identity import FileIdentityResolver

        path = tmp_path / "identity.json"
        r1 = FileIdentityResolver(path=path)
        r1.link("telegram", "12345", "alice")
        r1.link("discord", "snowflake-1", "alice")

        # New instance, same file
        r2 = FileIdentityResolver(path=path)
        assert r2.resolve("telegram", "12345") == "alice"
        assert r2.resolve("discord", "snowflake-1") == "alice"

    def test_unlink_persists(self, tmp_path):
        from praisonaiagents.session.identity import FileIdentityResolver

        path = tmp_path / "identity.json"
        r1 = FileIdentityResolver(path=path)
        r1.link("telegram", "12345", "alice")
        r1.unlink("telegram", "12345")

        r2 = FileIdentityResolver(path=path)
        assert r2.resolve("telegram", "12345") == "telegram:12345"

    def test_corrupt_file_does_not_crash(self, tmp_path):
        from praisonaiagents.session.identity import FileIdentityResolver

        path = tmp_path / "identity.json"
        path.write_text("{not valid json", encoding="utf-8")
        r = FileIdentityResolver(path=path)
        # Falls back to empty state
        assert r.resolve("telegram", "12345") == "telegram:12345"

    def test_satisfies_protocol(self, tmp_path):
        from praisonaiagents.session.identity import (
            FileIdentityResolver,
            IdentityResolverProtocol,
        )
        r = FileIdentityResolver(path=tmp_path / "identity.json")
        assert isinstance(r, IdentityResolverProtocol)

    def test_separator_in_platform_round_trips(self, tmp_path):
        from praisonaiagents.session.identity import FileIdentityResolver

        path = tmp_path / "identity.json"
        FileIdentityResolver(path=path).link("a::b", "c", "alice")

        r2 = FileIdentityResolver(path=path)
        assert r2.resolve("a::b", "c") == "alice"
        links = r2.links_for("alice")
        assert [(link.platform, link.platform_user_id) for link in links] == [
            ("a::b", "c")
        ]

    def test_separator_in_user_id_round_trips(self, tmp_path):
        from praisonaiagents.session.identity import FileIdentityResolver

        path = tmp_path / "identity.json"
        FileIdentityResolver(path=path).link("telegram", "x::y", "alice")

        r2 = FileIdentityResolver(path=path)
        assert r2.resolve("telegram", "x::y") == "alice"

    def test_separator_collision_pair_both_survive(self, tmp_path):
        """("a::b", "c") and ("a", "b::c") are distinct links."""
        from praisonaiagents.session.identity import FileIdentityResolver

        path = tmp_path / "identity.json"
        r1 = FileIdentityResolver(path=path)
        r1.link("a::b", "c", "alice")
        r1.link("a", "b::c", "carol")

        r2 = FileIdentityResolver(path=path)
        assert r2.resolve("a::b", "c") == "alice"
        assert r2.resolve("a", "b::c") == "carol"

    def test_legacy_separator_format_file_loads(self, tmp_path):
        """Files written with "{platform}::{user}" keys still load."""
        import json

        from praisonaiagents.session.identity import FileIdentityResolver

        path = tmp_path / "identity.json"
        path.write_text(
            json.dumps(
                {"links": {"telegram::12345": "alice", "discord::snowflake-1": "alice"}}
            ),
            encoding="utf-8",
        )
        r = FileIdentityResolver(path=path)
        assert r.resolve("telegram", "12345") == "alice"
        assert r.resolve("discord", "snowflake-1") == "alice"

        # A later mutation rewrites the file; legacy links must survive it.
        r.link("a::b", "c", "alice")
        r2 = FileIdentityResolver(path=path)
        assert r2.resolve("telegram", "12345") == "alice"
        assert r2.resolve("a::b", "c") == "alice"

    def test_legacy_key_that_is_valid_json_array_loads_as_legacy(self, tmp_path):
        """Unversioned files are legacy even when a key parses as JSON.

        The old resolver stored platform='["telegram","' and
        platform_user_id='"]' under the key '["telegram","::"]', which is
        also the JSON encoding of ("telegram", "::"). The file-level
        version, not the key shape, must decide how it decodes.
        """
        import json

        from praisonaiagents.session.identity import FileIdentityResolver

        path = tmp_path / "identity.json"
        path.write_text(
            json.dumps({"links": {'["telegram","::"]': "alice"}}),
            encoding="utf-8",
        )
        r = FileIdentityResolver(path=path)
        assert r.resolve('["telegram","', '"]') == "alice"
        assert r.resolve("telegram", "::") == "telegram:::"

        # Migration on the next mutation preserves the original pair and
        # stamps the new format version.
        r.link("discord", "snowflake-1", "alice")
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["version"] == 2
        r2 = FileIdentityResolver(path=path)
        assert r2.resolve('["telegram","', '"]') == "alice"
        assert r2.resolve("telegram", "::") == "telegram:::"
        assert r2.resolve("discord", "snowflake-1") == "alice"

    def test_versioned_key_decodes_as_json_not_legacy(self, tmp_path):
        """The same key string means the JSON pair in a versioned file."""
        import json

        from praisonaiagents.session.identity import FileIdentityResolver

        path = tmp_path / "identity.json"
        path.write_text(
            json.dumps({"version": 2, "links": {'["telegram","::"]': "alice"}}),
            encoding="utf-8",
        )
        r = FileIdentityResolver(path=path)
        assert r.resolve("telegram", "::") == "alice"
        assert r.resolve('["telegram","', '"]') == '["telegram",":"]'

    def test_written_file_is_versioned(self, tmp_path):
        import json

        from praisonaiagents.session.identity import FileIdentityResolver

        path = tmp_path / "identity.json"
        FileIdentityResolver(path=path).link("telegram", "12345", "alice")
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data == {"version": 2, "links": {'["telegram","12345"]': "alice"}}

    def test_legacy_user_id_with_separator_migrates(self, tmp_path):
        """Legacy keys split on the first "::", as the old resolver did."""
        import json

        from praisonaiagents.session.identity import FileIdentityResolver

        path = tmp_path / "identity.json"
        path.write_text(
            json.dumps({"links": {"telegram::x::y": "alice"}}), encoding="utf-8"
        )
        r = FileIdentityResolver(path=path)
        assert r.resolve("telegram", "x::y") == "alice"
        r.link("discord", "snowflake-1", "alice")
        assert FileIdentityResolver(path=path).resolve("telegram", "x::y") == "alice"

    def test_versioned_malformed_keys_skipped_valid_kept(self, tmp_path):
        import json

        from praisonaiagents.session.identity import FileIdentityResolver

        path = tmp_path / "identity.json"
        path.write_text(
            json.dumps(
                {
                    "version": 2,
                    "links": {
                        '["telegram","12345"]': "alice",
                        "discord::snowflake-1": "bob",
                        '["only-one"]': "carol",
                        "[1,2]": "dave",
                        '["slack","U1"]': 42,
                    },
                }
            ),
            encoding="utf-8",
        )
        r = FileIdentityResolver(path=path)
        assert r.resolve("telegram", "12345") == "alice"
        assert r.resolve("discord", "snowflake-1") == "discord:snowflake-1"
        assert r.resolve("slack", "U1") == "slack:U1"
        assert r.links_for("bob") == []
        assert r.links_for("carol") == []
        assert r.links_for("dave") == []

    @pytest.mark.parametrize("version", [1, 3, "2", True, None])
    def test_unknown_version_not_decoded_or_overwritten(self, tmp_path, version):
        """A format this build does not understand is left untouched.

        Only an absent ``version`` field means legacy; an explicit
        ``null`` is a present, unrecognised version. Mutations raise
        instead of reporting success for a change that cannot persist,
        and leave both the file and the in-memory links unchanged.
        """
        import json

        from praisonaiagents.errors import PraisonAIError
        from praisonaiagents.session.identity import (
            FileIdentityResolver,
            UnsupportedIdentityFormatError,
        )

        assert issubclass(UnsupportedIdentityFormatError, ValueError)
        assert issubclass(UnsupportedIdentityFormatError, PraisonAIError)

        path = tmp_path / "identity.json"
        original = json.dumps(
            {"version": version, "links": {'["telegram","12345"]': "alice"}}
        )
        path.write_text(original, encoding="utf-8")
        r = FileIdentityResolver(path=path)
        assert r.resolve("telegram", "12345") == "telegram:12345"

        with pytest.raises(
            UnsupportedIdentityFormatError, match="unsupported identity file format"
        ):
            r.link("discord", "snowflake-1", "alice")
        with pytest.raises(
            UnsupportedIdentityFormatError, match="unsupported identity file format"
        ):
            r.unlink("telegram", "12345")
        assert r.resolve("discord", "snowflake-1") == "discord:snowflake-1"
        assert path.read_text(encoding="utf-8") == original

    def test_unsupported_version_direct_mutation_rolled_back(self, tmp_path):
        """Subclasses that write _links then flush must not keep the change.

        StoreBackedIdentityResolver.link_paired() materialises links
        directly in memory before flushing; on an unsupported file the
        flush must reject and restore the loaded state.
        """
        import json

        from praisonaiagents.session.identity import (
            FileIdentityResolver,
            UnsupportedIdentityFormatError,
        )

        path = tmp_path / "identity.json"
        original = json.dumps({"version": 3, "links": {}})
        path.write_text(original, encoding="utf-8")
        r = FileIdentityResolver(path=path)
        with r._lock:
            r._links[("telegram", "u1")] = "alice"
        with pytest.raises(UnsupportedIdentityFormatError):
            r._flush()
        assert r.resolve("telegram", "u1") == "telegram:u1"
        assert r.links_for("alice") == []
        assert path.read_text(encoding="utf-8") == original

    def test_file_permissions_restricted(self, tmp_path):
        import sys
        if sys.platform.startswith("win"):
            pytest.skip("chmod semantics differ on Windows")

        from praisonaiagents.session.identity import FileIdentityResolver

        path = tmp_path / "identity.json"
        r = FileIdentityResolver(path=path)
        r.link("telegram", "12345", "alice")
        # 0o600 = owner-only read/write
        mode = path.stat().st_mode & 0o777
        assert mode == 0o600
