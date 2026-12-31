"""A scripted OpenAI-compatible server on 127.0.0.1, for the cases shared with the JavaScript package.

The words of a reply are those of tests/helpers/http-model-server.ts there. A request takes the
first reply that is left; a reply with "when" waits for a request whose last message contains that text.
Replies with "together" are sent once all of them have been asked for.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class ModelServer:
    def __init__(self, replies, on_request):
        self.replies = list(replies)
        self.lock = threading.Lock()
        self.together = threading.Barrier(sum("together" in reply for reply in self.replies) or 1)
        self.bodies = []
        self.on_request = on_request
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                with owner.lock:
                    owner.bodies.append(body)
                    on_request(body)
                    index, reply = len(owner.bodies) - 1, owner.take(str(body["messages"][-1]["content"]))
                if reply.get("together"):
                    try:
                        owner.together.wait(timeout=2)
                    except threading.BrokenBarrierError:
                        reply = {"status": 400, "error": {"message": "The other requests did not come"}}
                owner.answer(self, body, index, reply)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"
        threading.Thread(target=self.http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()

    def take(self, asked):
        for n, reply in enumerate(self.replies):
            if reply.get("when", "") in asked:
                return self.replies.pop(n)
        return {"status": 400, "error": {"message": "No scripted reply left"}}

    def answer(self, handler, body, index, reply):
        status = reply.get("status", 200)
        kind = "application/json"
        if status >= 400:
            error = {"message": "scripted error", "type": "scripted_error", "param": None, "code": None}
            data = json.dumps({"error": {**error, **reply.get("error", {})}})
        else:
            message, finish = self.message(reply, index)
            if body.get("stream"):
                kind = "text/event-stream"
                data = self.streamed(message, finish)
            else:
                data = json.dumps({
                    "id": f"reply-{index}", "object": "chat.completion", "created": 1, "model": body["model"],
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                })
        data = data.encode()
        handler.send_response(status)
        for name, value in {"content-type": kind, "content-length": str(len(data)), **reply.get("headers", {})}.items():
            handler.send_header(name, value)
        handler.end_headers()
        handler.wfile.write(data)

    @staticmethod
    def message(reply, index):
        calls = [
            {"id": f"call_{index}_{n}", "type": "function", "function": {
                "name": tool["name"],
                "arguments": tool["args"] if isinstance(tool.get("args"), str) else json.dumps(tool.get("args", {})),
            }}
            for n, tool in enumerate(reply.get("tools", []))
        ]
        message = {"role": "assistant", "content": reply.get("text")}
        if calls:
            message["tool_calls"] = calls
        return message, reply.get("finish") or ("tool_calls" if calls else "stop")

    @staticmethod
    def streamed(message, finish):
        delta = dict(message)
        if "tool_calls" in delta:
            delta["tool_calls"] = [{**call, "index": n} for n, call in enumerate(delta["tool_calls"])]
        lines = [
            json.dumps({"id": "reply", "object": "chat.completion.chunk", "created": 1, "model": "m",
                        "choices": [{"index": 0, "delta": part, "finish_reason": end}]})
            for part, end in ((delta, None), ({}, finish))
        ]
        return "".join(f"data: {line}\n\n" for line in [*lines, "[DONE]"])
