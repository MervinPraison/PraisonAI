"""ImageAgent uploads the picture itself, and asks for variations as an edit."""

import base64
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import ImageAgent
from praisonaiagents.agent import image_agent

PNG = b"\x89PNG\r\n\x1a\nPICTURE"
MASK = b"\x89PNG\r\n\x1a\nMASK"


@pytest.fixture
def server():
    """A stand-in for the images API; LiteLLM itself is real."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, body))
            answer = b'{"created": 1, "data": [{"b64_json": "aGk="}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    http.requests = requests
    http.agent = lambda **kw: ImageAgent(
        verbose=False, api_base=f"http://127.0.0.1:{http.server_port}/v1", api_key="sk-x", **kw)
    yield http
    http.shutdown()
    http.server_close()


@pytest.fixture
def photo(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    path = tmp_path / "photo.png"
    path.write_bytes(PNG)
    return str(path)


def test_edit_uploads_the_files_not_their_paths(server, photo, tmp_path):
    mask = tmp_path / "mask.png"
    mask.write_bytes(MASK)
    server.agent().edit(photo, "Add clouds", mask=str(mask))
    (path, body), = server.requests
    assert path == "/v1/images/edits"
    assert PNG in body and MASK in body
    assert photo.encode() not in body and str(mask).encode() not in body


def test_edit_uploads_each_picture_of_a_list(server, photo):
    server.agent().edit([photo, MASK], "Combine them")
    (_, body), = server.requests
    assert PNG in body and MASK in body and photo.encode() not in body


def test_edit_takes_base64_text_and_refuses_a_wrong_path(server, photo):
    picture = PNG + bytes(range(256)) * 20  # as a path, this would be too long
    server.agent().edit(base64.b64encode(picture).decode(), "Add clouds")
    (_, body), = server.requests
    assert picture in body
    for wrong in ("missing.png", "folder/" * 20 + "missing"):
        with pytest.raises(FileNotFoundError):
            server.agent().edit(wrong, "Add clouds")


def test_edit_uploads_the_content_of_a_url(server, monkeypatch):
    monkeypatch.setattr(image_agent, "_download", lambda url: PNG)
    server.agent().edit("https://example.com/photo.png?x=1", "Add clouds")
    (_, body), = server.requests
    assert PNG in body and b"example.com" not in body


def test_edit_uploads_the_content_of_a_data_uri(server):
    server.agent().edit("data:image/png;base64," + base64.b64encode(PNG).decode(), "Add clouds")
    (_, body), = server.requests
    assert PNG in body and b"data:image" not in body


def test_edit_does_not_fetch_a_private_address(server, monkeypatch):
    monkeypatch.delenv("ALLOW_LOCAL_CRAWL", raising=False)
    with pytest.raises(ValueError, match="private or internal"):
        server.agent().edit("http://169.254.169.254/photo.png", "Add clouds")
    assert server.requests == []


def test_a_missing_file_fails_before_a_request(server, tmp_path):
    with pytest.raises(FileNotFoundError):
        server.agent().edit(str(tmp_path / "none.png"), "Add clouds")
    assert server.requests == []


@pytest.mark.parametrize("model", [None, "gpt-image-2.6-flare"])
def test_variation_is_an_edit(server, photo, model):
    result = server.agent(**({"llm": model} if model else {})).variation(
        photo, n=3, size="1024x1024", response_format="b64_json")
    assert result.images
    (path, body), = server.requests
    assert path == "/v1/images/edits"
    assert PNG in body and b"variation of this image" in body
    assert b'name="n"\r\n\r\n3\r\n' in body and b"1024x1024" in body
    assert b"response_format" not in body  # GPT image models reject it


def test_variation_uploads_a_list_and_a_mask(server, photo, tmp_path):
    mask = tmp_path / "mask.png"
    mask.write_bytes(MASK)
    server.agent().variation([photo], mask=str(mask))
    (_, body), = server.requests
    assert PNG in body and MASK in body and photo.encode() not in body


@pytest.mark.asyncio
async def test_variation_takes_a_prompt_of_its_own(server, photo):
    await server.agent().avariation(photo, prompt="Same cat, at night")
    (_, body), = server.requests
    assert b"Same cat, at night" in body and b"variation of this image" not in body


@pytest.mark.parametrize("llm,model", [("openai/dall-e-2", None), (None, "openai/dall-e-2")])
def test_a_server_that_still_has_dalle2_gets_a_variation_request(server, photo, llm, model):
    server.agent(llm=llm).variation(photo, **({"model": model} if model else {}))
    (path, body), = server.requests
    assert path == "/v1/images/variations" and PNG in body


def test_a_model_for_one_variation_replaces_the_one_of_the_agent(server, photo):
    server.agent(llm="openai/dall-e-2").variation(
        photo, model="openai/gpt-image-2.5-flare", response_format="b64_json")
    (path, body), = server.requests
    assert path == "/v1/images/edits" and b"gpt-image-2.5-flare" in body
    assert b"variation of this image" in body and b"response_format" not in body
