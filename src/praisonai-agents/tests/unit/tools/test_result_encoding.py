"""Every path sends the model the same encoding of a tool result (#7570)."""

import asyncio
import dataclasses
import datetime
import json
import reprlib
import threading
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from pydantic import (VERSION, BaseModel, ConfigDict, Field, PrivateAttr, RootModel, SecretStr, computed_field,
                      field_serializer, model_serializer)

from praisonaiagents import Agent, BaseTool
from praisonaiagents.tools.result_encoding import EMPTY_TOOL_RESULT, serialize_tool_result

PYDANTIC_VERSION = tuple(map(int, VERSION.split(".")[:2]))


class Order(BaseModel):
    name: str
    when: datetime.date


@dataclass
class Point:
    x: int
    y: int


@dataclass
class Account:
    name: str
    token: str = dataclasses.field(default="t0k", repr=False)


class Login(BaseModel):
    user: str = "u"
    token: str = Field(default="t0k", repr=False)
    account: Account = Field(default_factory=lambda: Account("a"))


@dataclass
class Badge:
    name: str = "a"
    token: str = "t0k"

    def __repr__(self):
        return f"Badge({self.name})"


@dataclass
class Label:
    name: str = "a"
    token: str = "t0k"

    def __str__(self):
        return f"Label {self.name}"


@dataclass(repr=False)
class Quiet:
    x: int = 1
    token: str = dataclasses.field(default="t0k", repr=False)


class QuietModel(BaseModel):
    x: int = 1
    __repr__ = object.__repr__


@dataclass
class NotFound(KeyError):
    key: str = "k"


@dataclass
class Recursive:
    name: str = "a"
    token: str = "t0k"

    @reprlib.recursive_repr()
    def __repr__(self):
        return f"Recursive({self.name})"


@dataclass(repr=False)
class QuietLabel(Label):
    pass


class Named:
    def __str__(self):
        return "Named a"


class BadgeModel(BaseModel):
    name: str = "a"
    token: str = "t0k"

    def __repr__(self):
        return f"BadgeModel({self.name})"


class LabelModel(BaseModel):
    name: str = "a"
    token: str = "t0k"

    def __str__(self):
        return f"LabelModel {self.name}"


class Holder(BaseModel):
    name: str = "h"
    item: object = None


class Color(Enum):
    RED = "red"
    NONE = None


class Measurement(BaseModel):
    value: float = 1.2
    error: float = 0.1


class Feed(BaseModel):
    """Its serializer can run only once."""

    _rows: object = PrivateAttr(default_factory=lambda: iter([1, 2]))

    @model_serializer
    def dump(self):
        return {"rows": list(self._rows)}


class TestSerializeToolResult:
    def test_none_becomes_the_empty_sentence(self):
        assert serialize_tool_result(None) == EMPTY_TOOL_RESULT

    def test_strings_are_json_encoded(self):
        # The native loop contract (test_native_falsey_tool_results) pins
        # string results as JSON, so the shared serialiser keeps it.
        assert serialize_tool_result("plain") == '"plain"'
        assert serialize_tool_result("") == '""'

    def test_json_values_are_unchanged(self):
        assert serialize_tool_result({"ok": True, "items": [1, 2], "none": None}) == (
            '{"ok": true, "items": [1, 2], "none": null}'
        )

    def test_pydantic_model_dumps_as_json(self):
        assert serialize_tool_result(Order(name="a", when=datetime.date(2026, 1, 2))) == (
            '{"name": "a", "when": "2026-01-02"}'
        )

    def test_dataclass_dumps_as_json(self):
        assert serialize_tool_result(Point(1, 2)) == '{"x": 1, "y": 2}'

    def test_datetime_and_decimal_leaves(self):
        assert serialize_tool_result(
            {"at": datetime.datetime(2026, 1, 2, 3, 4), "price": Decimal("1.50")}
        ) == '{"at": "2026-01-02T03:04:00", "price": "1.50"}'

    def test_set_bytes_and_enum_leaves(self):
        # bytes keep their lossless repr (``b'x\\xff'``) instead of a lossy
        # decode, so distinct binary receipts stay distinguishable (review).
        expected = json.dumps({"tags": ["a", "b"], "data": str(b"x\xff"), "c": "red"})
        assert serialize_tool_result({"tags": {"b", "a"}, "data": b"x\xff", "c": Color.RED}) == expected

    def test_text_in_any_language_is_not_escaped(self):
        assert serialize_tool_result({"\u0b9a\u0bca\u0bb2\u0bcd": "\u4f60\u597d \U0001f600"}) == (
            '{"\u0b9a\u0bca\u0bb2\u0bcd": "\u4f60\u597d \U0001f600"}'
        )
        value = {("\u00e9", 1): 1}  # the text fallback too
        assert serialize_tool_result(value) == '{"result": "%s"}' % value

    def test_only_a_lone_surrogate_is_escaped(self):
        # It cannot be sent as UTF-8; the text around it stays readable.
        text = serialize_tool_result({"file": "\u00e9\udcff.txt"})
        assert text == '{"file": "\u00e9\\udcff.txt"}'
        assert json.loads(text) == {"file": "\u00e9\udcff.txt"}

    def test_nested_dataclass_omits_unset_fields(self):
        @dataclass
        class Partial:
            count: int
            later: str = dataclasses.field(init=False, repr=False)

        @dataclass
        class Outer:
            name: str
            inner: "Point"

        assert serialize_tool_result({"receipt": Partial(0)}) == '{"receipt": {"count": 0}}'
        assert serialize_tool_result(Outer("a", Point(1, 2))) == '{"name": "a", "inner": {"x": 1, "y": 2}}'

    def test_hidden_fields_are_left_out_at_any_depth_of_a_model(self):
        # Pydantic dumps what is inside a model itself, so it must be told.
        class Logins(RootModel):
            root: list[Login]

        class Outer(BaseModel):
            by_name: dict[str, Login] = Field(default={"x": Login()}, serialization_alias="byName")
            pair: tuple = (1, Account("b"))
            logins: Logins = Logins([Login()])
            untyped: object = Login()

            @computed_field(repr=False)
            @property
            def secret(self) -> str:
                return "t0k"

            @computed_field
            @property
            def owner(self) -> Account:
                return Account("c")

        login = {"user": "u", "account": {"name": "a"}}
        assert json.loads(serialize_tool_result([Outer()])) == [{
            "by_name": {"x": login}, "pair": [1, {"name": "b"}], "logins": [login],
            "untyped": login, "owner": {"name": "c"}}]

    def test_a_set_leaves_hidden_fields_out_and_excluded_fields_stay_out(self):
        @dataclass(frozen=True)
        class Key:
            name: str = "k"
            token: str = dataclasses.field(default="t0k", repr=False)

        class Ring(BaseModel):
            name: str = "r"
            keys: set[Key] = {Key()}
            spare: set[Key] = Field(default={Key()}, exclude=True)
            code: str = Field(default="c0de", exclude=True)

        assert json.loads(serialize_tool_result([Ring()])) == [{"name": "r", "keys": [{"name": "k"}]}]

    def test_dict_keys_beside_hidden_fields_are_written_as_pydantic_does(self):
        class Days(BaseModel):
            by_day: dict[datetime.date, list[Account]]
            code: str = Field(default="c0de", exclude=True)

        value = Days(by_day={datetime.date(2026, 1, 2): [Account("a")]})
        assert serialize_tool_result(value) == '{"by_day": {"2026-01-02": [{"name": "a"}]}}'

    def test_computed_fields_are_read_once(self):
        class Table(BaseModel):
            hidden: str = Field(default="t0k", repr=False)
            _source: object = PrivateAttr(default_factory=lambda: iter([1, 2]))

            @computed_field
            @property
            def rows(self) -> list:
                return list(self._source)

        class Page(BaseModel):
            table: Table = Field(default_factory=Table)

        assert json.loads(serialize_tool_result(Table())) == {"rows": [1, 2]}
        assert json.loads(serialize_tool_result(Page())) == {"table": {"rows": [1, 2]}}

    @pytest.mark.parametrize("mode", ["plain", "wrap", "text"])
    def test_a_model_serializer_does_not_bring_hidden_fields_back(self, mode):
        class Card(BaseModel):
            name: str = "a"
            number: str = "1234"
            token: str = Field(default="t0k", repr=False)
            code: str = Field(default="c0de", exclude=True)
            login: Login = Login()

            if mode == "wrap":
                @model_serializer(mode="wrap")
                def dump(self, handler):
                    return {**handler(self), "number": "***", "key": self.token}
            else:
                @model_serializer
                def dump(self):
                    if mode == "text":
                        return f"{self.name} {self.token}"
                    return {"name": self.name, "number": "***", "token": self.token, "login": self.login}

        login = {"user": "u", "account": {"name": "a"}}
        expected = "a ***" if mode == "text" else {"name": "a", "number": "***", "login": login}
        assert json.loads(serialize_tool_result([Card()])) == [expected]

    @pytest.mark.parametrize("written, expected", [
        (lambda v: "***", "***"),
        (lambda v: v, {"name": "a", "password": "pw"}),
        (lambda v: {"profile": [v, v]}, {"profile": [{"name": "a", "password": "pw"}] * 2}),
        (lambda v: {"name": "***"}, {"name": "***"}),
    ], ids=["mask", "same", "reshaped", "shorter"])
    @pytest.mark.parametrize("kind", ["field", "computed", "model"])
    def test_a_parents_serializer_is_respected(self, kind, written, expected):
        class User(BaseModel):
            name: str = "a"
            password: str = "pw"
            token: str = Field(default="t0k", repr=False)

        class Outer(BaseModel):
            if kind == "computed":
                @computed_field
                @property
                def user(self) -> User:
                    return User()
            else:
                user: User = User()

            if kind == "model":
                @model_serializer
                def dump(self):
                    return {"user": written(self.user)}
            else:
                @field_serializer("user")
                def dump(self, value):
                    return written(value)

        assert json.loads(serialize_tool_result(Outer())) == {"user": expected}

    def test_a_parents_serializer_is_respected_for_a_class_with_its_own_text(self):
        class Outer(BaseModel):
            badge: Badge = Badge()
            plain: Badge = Badge()

            @field_serializer("badge")
            def dump(self, value):
                return {"name": "***"}

        assert json.loads(serialize_tool_result(Outer())) == {"badge": {"name": "***"}, "plain": "Badge(a)"}

    def test_a_parents_serializer_may_replace_what_json_cannot_hold(self):
        class Client(BaseModel):
            password: str = "pw"
            token: str = Field(default="t0k", repr=False)
            handle: object = Field(default_factory=object)

        class Outer(BaseModel):
            client: Client = Field(default_factory=Client)
            shown: Client = Field(default_factory=Client)

            @field_serializer("client", "shown")
            def dump(self, value, info):
                return "***" if info.field_name == "client" else {"id": 1, "token": value.token}

        assert json.loads(serialize_tool_result(Outer())) == {"client": "***", "shown": {"id": 1}}

    def test_the_declared_type_decides_which_fields_are_sent(self):
        class PublicUser(BaseModel):
            name: str = "a"
            token: str = Field(default="t0k", repr=False)

        class InternalUser(PublicUser):
            password: str = "pw"

        class Outer(BaseModel):
            user: PublicUser = InternalUser()
            users: list[PublicUser] = [InternalUser(), PublicUser(name="b")]

            @computed_field
            @property
            def owner(self) -> PublicUser:
                return InternalUser()

        assert json.loads(serialize_tool_result(Outer())) == {
            "user": {"name": "a"}, "users": [{"name": "a"}, {"name": "b"}], "owner": {"name": "a"}}

    @pytest.mark.skipif(PYDANTIC_VERSION < (2, 11), reason="serialize_by_alias is new in Pydantic 2.11")
    def test_aliases_are_kept_beside_hidden_fields(self):
        class Outer(BaseModel):
            model_config = ConfigDict(serialize_by_alias=True)
            login: Account = Field(default=Account("a"), serialization_alias="account")
            pin: str = Field(default="t0k", repr=False, serialization_alias="code")

            @computed_field(alias="boss")
            @property
            def owner(self) -> Account:
                return Account("b")

        assert json.loads(serialize_tool_result(Outer())) == {"account": {"name": "a"}, "boss": {"name": "b"}}

    @pytest.mark.skipif(PYDANTIC_VERSION < (2, 11), reason="serialize_by_alias is new in Pydantic 2.11")
    def test_a_visible_field_may_have_the_name_of_a_hidden_one_as_its_alias(self):
        class Card(BaseModel):
            model_config = ConfigDict(serialize_by_alias=True)
            token: str = Field(default="t0k", repr=False, serialization_alias="secret")
            label: str = Field(default="x", serialization_alias="token")

        assert json.loads(serialize_tool_result([Card()])) == [{"token": "x"}]

    @pytest.mark.parametrize("arrange", [
        lambda v: dict(reversed(v.items())),
        lambda v: dict(sorted(v.items(), key=lambda kv: kv[0] != "note")),
        lambda v: {"all": [*reversed(v.values())]},
    ], ids=["reversed", "sorted", "moved"])
    def test_a_serializer_may_reorder_or_move_entries(self, arrange):
        class Outer(BaseModel):
            items: dict = {"login": Account("a"), "badge": Badge("b"), "note": {"token": "shown"}, "n": 1}

            @field_serializer("items")
            def dump(self, value):
                return arrange(value)

        expected = {"login": {"name": "a"}, "badge": "Badge(b)", "note": {"token": "shown"}, "n": 1}
        assert json.loads(serialize_tool_result(Outer())) == {"items": arrange(expected)}

    def test_a_visible_field_with_the_key_and_value_of_a_hidden_one_is_kept(self):
        class User(BaseModel):
            id: int = Field(default=1, repr=False)
            name: str = "a"

        class Order(BaseModel):
            id: int = 1
            user: User = User()
            link: dict = {"id": 1}

        assert json.loads(serialize_tool_result(Order())) == {"id": 1, "user": {"name": "a"}, "link": {"id": 1}}

    @pytest.mark.parametrize("secret", [
        "x" * 100_000, {"a": [1]}, [{1: 2}], {"b", "a"}, Color.RED, datetime.date(2026, 1, 2),
        float("nan"), None, Account("b"), pytest.param(SecretStr("s"), marks=pytest.mark.skipif(
            PYDANTIC_VERSION < (2, 11), reason="2.10 cannot write one it finds in an untyped place"))],
        ids=lambda v: type(v).__name__)
    def test_a_hidden_value_of_any_type_is_found_in_a_dict_no_class_writes(self, secret):
        class User(BaseModel):
            name: str = "a"
            token: object = Field(default=None, repr=False)

        class Staff(User):
            password: str = "pw"

        class Outer(BaseModel):
            user: User  # written with the keys of ``User``
            short: object

            @field_serializer("short")
            def dump(self, value):
                return {"id": 1, "token": value.token}

        staff = Staff(token=secret)
        assert json.loads(serialize_tool_result(Outer(user=staff, short=staff))) == {
            "user": {"name": "a"}, "short": {"id": 1}}

    def test_a_hidden_value_that_reads_differently_each_time_is_left_out(self):
        class Once(BaseModel):
            name: str = "a"
            rows: object = Field(default_factory=lambda: iter([1, 2]), repr=False)

        class Outer(BaseModel):
            once: Once = Field(default_factory=Once)

        assert json.loads(serialize_tool_result(Outer())) == {"once": {"name": "a"}}

    def test_what_a_model_serializer_adds_is_kept(self):
        class Card(BaseModel):
            role: str = "admin"
            login: str = Field(default="admin", repr=False)

            @model_serializer(mode="wrap")
            def dump(self, handler):
                return {**handler(self), "type": "card"}

        assert json.loads(serialize_tool_result([Card()])) == [{"role": "admin", "type": "card"}]

    def test_own_text_belongs_to_its_object(self):
        class Job(BaseModel):
            name: str = "j"
            _id: int = PrivateAttr(0)

            def __repr__(self):
                return f"Job {self._id}"

        class Pin(RootModel[int]):
            def __repr__(self):
                return "***"

        class Money(RootModel[int]):
            def __str__(self):
                return f"{self.root} USD"

        class Tags(RootModel[list]):
            def __str__(self):
                return ", ".join(self.root)

        class Outer(BaseModel):
            tags: Tags = Tags([])
            rows: list = []
            jobs: list[Job] = [Job(), Job()]
            pin: Pin = Pin(4321)
            price: Money = Money(5)
            count: int = 5  # equals the price, and is not one

        value = Outer()
        value.jobs[0]._id, value.jobs[1]._id = 1, 2
        assert json.loads(serialize_tool_result(value)) == {
            "tags": [], "rows": [], "jobs": ["Job 1", "Job 2"], "pin": "***", "price": 5, "count": 5}

    def test_serializers_without_hidden_fields_are_used_as_written(self):
        class Price(BaseModel):
            amount: int = 5

            @model_serializer
            def dump(self):
                return {"text": f"{self.amount} USD"}

        assert serialize_tool_result(Price()) == '{"text": "5 USD"}'

    def test_other_objects_inside_a_result_read_as_python_prints_them(self):
        class Handle:
            def __str__(self):
                return "raw"

            def __repr__(self):
                return "Handle(***)"

        assert serialize_tool_result([Handle()]) == '["Handle(***)"]'
        assert serialize_tool_result(Handle()) == '"raw"'

    def test_unencodable_value_falls_back_to_text(self):
        # A dict with tuple keys cannot be JSON-encoded; the text fallback
        # keeps the completed tool's result deliverable (Issue #7570 review).
        value = {("k", 1): "v"}
        assert json.loads(serialize_tool_result(value)) == {"result": str(value)}

    def test_recursive_dataclass_falls_back_to_text(self):
        # A self-referential dataclass would recurse forever; the shared
        # serialiser falls back to text instead of turning the review's
        # returned value into a RecursionError.
        @dataclass
        class Node:
            child: object = None

        node = Node()
        node.child = node
        assert json.loads(serialize_tool_result(node)) == {"result": str(node)}

    def test_assigned_init_false_dataclass_field_is_kept(self):
        # init=False fields assigned by __post_init__ or carrying a default
        # hold real values and must not be dropped.
        @dataclass
        class Total:
            base: int
            total: int = dataclasses.field(init=False, default=7)

        @dataclass
        class Computed:
            base: int
            total: int = dataclasses.field(init=False)

            def __post_init__(self):
                self.total = self.base * 2

        assert serialize_tool_result(Total(1)) == '{"base": 1, "total": 7}'
        assert serialize_tool_result(Computed(3)) == '{"base": 3, "total": 6}'

    def test_list_of_models(self):
        assert serialize_tool_result([Order(name="a", when=datetime.date(2026, 1, 2))]) == (
            '[{"name": "a", "when": "2026-01-02"}]'
        )


# --------------------------------------------------------------------------
# What each path really sends
# --------------------------------------------------------------------------

REQUESTS = []


class _Handler(BaseHTTPRequestHandler):
    """Asks for the first tool once, then answers; plain or streamed."""

    protocol_version = "HTTP/1.1"

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
        REQUESTS.append(req)
        if req.get("tools") and not any(m.get("role") == "tool" for m in req["messages"]):
            name = req["tools"][0]["function"]["name"]
            msg = {"role": "assistant", "content": None, "tool_calls": [{
                "index": 0, "id": "call_1", "type": "function", "function": {"name": name, "arguments": "{}"}}]}
            finish = "tool_calls"
        else:
            msg, finish = {"role": "assistant", "content": "All done now."}, "stop"
        base = {"id": "c1", "created": 0, "model": "gpt-4o-mini"}
        if req.get("stream"):
            chunks = [{**base, "object": "chat.completion.chunk",
                       "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
                      for delta, reason in ((msg, None), ({}, finish))]
            kind = "text/event-stream"
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        else:
            kind = "application/json"
            body = json.dumps({**base, "object": "chat.completion",
                               "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                               "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
        body = body.encode()
        self.send_response(200)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def stub(monkeypatch, tmp_path):
    REQUESTS.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    monkeypatch.setenv("OPENAI_BASE_URL", base)
    monkeypatch.setenv("OPENAI_API_BASE", base)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    yield base
    server.shutdown()


WHEN = datetime.date(2026, 1, 2)
VALUES = {
    "none": (None, EMPTY_TOOL_RESULT),
    "text": ("plain", '"plain"'),
    "tamil": ("\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd", '"\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd"'),
    "surrogate": ("\u00e9\ud800", '"\u00e9\\ud800"'),
    "dict": ({"ok": True}, '{"ok": true}'),
    "date_leaf": ({"at": WHEN}, '{"at": "2026-01-02"}'),
    "model": (Order(name="a", when=WHEN), '{"name": "a", "when": "2026-01-02"}'),
    "dataclass": (Point(1, 2), '{"x": 1, "y": 2}'),
    "hidden_field": (Account("a"), '{"name": "a"}'),
    "hidden_field_nested": ([Account("a")], '[{"name": "a"}]'),
    "hidden_field_in_model": (Login(), '{"user": "u", "account": {"name": "a"}}'),
    # Python's default text is an address or empty: the fields are sent instead.
    "no_repr": (Quiet(), '{"x": 1}'),
    "no_repr_nested": ({"a": [Quiet(), QuietModel()]}, '{"a": [{"x": 1}, {"x": 1}]}'),
    "exception_dataclass": ([NotFound(key="k")], '[{"key": "k"}]'),
    "models": ([Order(name="a", when=WHEN)], '[{"name": "a", "when": "2026-01-02"}]'),
    # A class that writes its own text is sent as that text, wherever it is.
    "own_repr": (Badge(), '"Badge(a)"'),
    "own_str": (Label(), '"Label a"'),
    "own_recursive_repr": (Recursive(), '"Recursive(a)"'),  # 3.13+ generates reprs with the same decorator
    "own_str_only_nested": ([QuietLabel(), Named()], '["Label a", "Named a"]'),
    "own_repr_model": (BadgeModel(), '"BadgeModel(a)"'),
    "own_str_model": (LabelModel(), '"LabelModel a"'),
    "own_text_nested": (Holder(item=[Badge(), LabelModel()]), '{"name": "h", "item": ["Badge(a)", "LabelModel a"]}'),
    "error_field": (Measurement(), '{"value": 1.2, "error": 0.1}'),
    "tuple_key": ({("k", 1): "v"}, json.dumps({"result": str({("k", 1): "v"})})),
}


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("mode", ["chat", "achat", "iter_stream"])
@pytest.mark.parametrize("value, expected", VALUES.values(), ids=VALUES.keys())
def test_every_path_sends_the_same_content(stub, route, mode, value, expected):
    def fetch():
        """Fetch the record."""
        return value

    kw = dict(llm="gpt-4o-mini") if route == "native" else \
        dict(llm="openai/local-model", base_url=stub, api_key="sk-local-fake")
    agent = Agent(name="m", instructions="hi", tools=[fetch], output="silent", **kw)
    if mode == "chat":
        agent.chat("go")
    elif mode == "achat":
        asyncio.run(agent.achat("go"))
    else:
        list(agent.iter_stream("go"))
    sent = [m["content"] for r in REQUESTS for m in r["messages"] if m.get("role") == "tool"]
    assert sent and sent[-1] == expected


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("key", ["none", "text", "tamil", "surrogate", "model", "hidden_field_nested", "error_field", "tuple_key"])
def test_durable_runs_send_the_same_content(stub, tmp_path, route, mode, key):
    """Any result keeps a durable turn alive and reads as on a normal one."""
    from praisonaiagents import ExecutionConfig

    value, expected = VALUES[key]

    def fetch():
        """Fetch the record."""
        return value

    path = str(tmp_path / "journal.db")
    kw = dict(llm="gpt-4o-mini") if route == "native" else \
        dict(llm="openai/local-model", base_url=stub, api_key="sk-local-fake")
    agent = Agent(name="m", instructions="hi", tools=[fetch], output="silent",
                  execution=ExecutionConfig(durable=True, journal_path=path), **kw)
    answer = agent.chat("go") if mode == "chat" else asyncio.run(agent.achat("go"))
    assert answer == "All done now."
    sent = [m["content"] for r in REQUESTS for m in r["messages"] if m.get("role") == "tool"]
    assert sent and sent[-1] == expected


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("mode", ["chat", "achat", "iter_stream"])
def test_showing_a_call_does_not_use_up_its_result(stub, route, mode):
    test_every_path_sends_the_same_content(stub, route, mode, Feed(), '{"rows": [1, 2]}')


def test_a_durable_run_returns_the_result_as_the_tool_gave_it(tmp_path):
    from praisonaiagents.agent.durable import DurableRunContext
    from praisonaiagents.runtime.journal import RunJournal

    journal = RunJournal(str(tmp_path / "journal.db"))
    journal.open_run("run", task="go")
    value = NotFound(key="k")
    execute = DurableRunContext(journal, "run", replaying=False).wrap_sync(lambda *a, **k: value)
    assert execute("fetch", {}, tool_call_id="c1") is value
    assert execute("fetch", {}, tool_call_id="c1") is value
    journal.close()


@pytest.mark.parametrize("make, expected", [
    (Feed, '{"rows": [1, 2]}'), (lambda: Color.NONE, EMPTY_TOOL_RESULT)], ids=["read_once", "null"])
def test_a_durable_run_and_its_resume_send_the_same_content(tmp_path, make, expected):
    test_resumed_durable_run_restores_what_the_model_read(tmp_path, make(), expected)


@pytest.mark.parametrize("value, expected", VALUES.values(), ids=VALUES.keys())
def test_resumed_durable_run_restores_what_the_model_read(tmp_path, value, expected):
    from praisonaiagents.agent.durable import DurableRunContext
    from praisonaiagents.runtime.journal import RunJournal

    journal = RunJournal(str(tmp_path / "journal.db"))
    journal.open_run("run", task="go")
    run = DurableRunContext(journal, "run", replaying=False)
    live = run.wrap_sync(lambda *a, **k: value)("fetch", {}, tool_call_id="c1")
    resumed = DurableRunContext(journal, "run", replaying=True).restore_messages([])
    assert serialize_tool_result(live) == resumed[-1]["content"] == expected
    journal.close()


class Greeter(BaseTool):
    name = "greet"
    description = "Greet someone."

    def run(self, who: str = "you") -> str:
        return f"hello {who}"


@pytest.mark.parametrize("mode, per_turn", [
    ("chat", False), ("chat", True), ("achat", False), ("achat", True), ("iter_stream", False)])
def test_native_route_offers_and_runs_base_tool_instances(stub, mode, per_turn):
    tools = [Greeter()]
    agent = Agent(name="m", instructions="hi", llm="gpt-4o-mini", output="silent",
                  tools=None if per_turn else tools)
    kw = {"tools": tools} if per_turn else {}
    if mode == "chat":
        agent.chat("go", **kw)
    elif mode == "achat":
        asyncio.run(agent.achat("go", **kw))
    else:
        list(agent.iter_stream("go"))
    assert REQUESTS[0]["tools"] == [tools[0].get_schema()]
    sent = [m["content"] for r in REQUESTS for m in r["messages"] if m.get("role") == "tool"]
    assert sent and sent[-1] == '"hello you"'


def test_image_in_a_content_field_hidden_from_repr_still_reaches_the_model(stub):
    @dataclass
    class Shot:
        title: str
        content: list = dataclasses.field(repr=False)

    def fetch():
        """Take a screenshot."""
        return Shot("home", [{"type": "image", "url": "https://example.com/a.png"}])

    Agent(name="m", instructions="hi", tools=[fetch], llm="gpt-4o-mini", output="silent").chat("go")
    assert "https://example.com/a.png" in json.dumps(REQUESTS[-1]["messages"])


@pytest.mark.parametrize("image, sent", [
    ({"type": "image", "url": "https://example.com/a.png"}, "https://example.com/a.png"),
    ({"type": "image", "data": b"\x89PNG", "mime_type": "image/png"}, "data:image/png;base64,"),
], ids=["url", "bytes"])
def test_image_in_a_model_is_sent_without_its_hidden_fields(stub, image, sent):
    class Shot(BaseModel):
        title: str = "home"
        token: str = Field(default="t0k", repr=False)
        content: list = Field(repr=False)

    def fetch():
        """Take a screenshot."""
        return Shot(content=[image])

    Agent(name="m", instructions="hi", tools=[fetch], llm="gpt-4o-mini", output="silent").chat("go")
    messages = json.dumps(REQUESTS[-1]["messages"])
    assert sent in messages and "home" in messages
    assert "t0k" not in messages


def test_image_in_a_class_with_its_own_text(stub):
    class Shot(BaseModel):
        token: str = "t0k"
        content: list

        def __str__(self):
            return "Shot of home"

    def fetch():
        """Take a screenshot."""
        return Shot(content=[{"type": "image", "data": b"\x89PNG", "mime_type": "image/png"}])

    Agent(name="m", instructions="hi", tools=[fetch], llm="gpt-4o-mini", output="silent").chat("go")
    messages = json.dumps(REQUESTS[-1]["messages"])
    assert "data:image/png;base64," in messages and "Shot of home" in messages
    assert "t0k" not in messages


def test_async_execution_returns_the_raw_value_like_sync(stub):
    point = Point(1, 2)

    def fetch():
        """Fetch the point."""
        return point

    def nothing():
        """Do nothing."""

    agent = Agent(name="m", instructions="hi", tools=[fetch, nothing], llm="gpt-4o-mini", output="silent")
    assert agent.execute_tool("fetch", {}) is point
    assert asyncio.run(agent.execute_tool_async("fetch", {})) is point
    assert asyncio.run(agent.execute_tool_async("nothing", {})) is None


def test_async_none_result_still_counts_as_progress(stub):
    def save():
        """Save, returning nothing."""

    agent = Agent(name="m", instructions="hi", tools=[save], llm="gpt-4o-mini", output="silent", autonomy=True)
    marked = []
    agent._doom_loop_tracker.mark_progress = marked.append
    assert asyncio.run(agent.execute_tool_async("save", {})) is None
    assert marked == ["tool:save"]


def test_adapter_error_dict_keeps_its_prose():
    from praisonaiagents.llm.adapters import DefaultAdapter

    message = DefaultAdapter().format_tool_result_message("get_order", {"error": "boom"})
    assert message["content"].startswith("Error: boom")


def test_ollama_prose_uses_the_encoding_only_for_non_json_values():
    from praisonaiagents.llm.adapters import OllamaAdapter

    def line(value):
        content = OllamaAdapter().format_tool_result_message("fetch", value)["content"]
        return next(x for x in content.splitlines() if x.startswith("Result: "))

    assert line("plain") == "Result: plain"
    assert line({"ok": True}) == "Result: {'ok': True}"
    assert line(Point(1, 2)) == 'Result: {"x": 1, "y": 2}'
