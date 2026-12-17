"""``async def`` middleware must be awaited on the sync hook path."""

import asyncio

from praisonaiagents.hooks.middleware import (
    MiddlewareManager,
    ModelResponse,
    ToolRequest,
    ToolResponse,
    after_model,
    after_tool,
    before_tool,
    wrap_tool_call,
)


@before_tool
async def _before(req):
    req.arguments["seen"] = True
    return req


@wrap_tool_call
async def _wrap(req, call_next):
    resp = call_next(req)
    resp.result = resp.result + "!"
    return resp


@after_tool
async def _after(resp):
    resp.result = resp.result.upper()
    return resp


@after_model
async def _after_model(resp):
    resp.content = resp.content + " (checked)"
    return resp


def _tool(req):
    return ToolResponse(tool_name=req.tool_name, result=f"ran {req.arguments}")


def _run_tool():
    mgr = MiddlewareManager([_before, _wrap, _after])
    return mgr.execute_tool_call(ToolRequest(tool_name="t", arguments={}), _tool)


def test_async_tool_middleware_sync_context():
    resp = _run_tool()
    assert isinstance(resp, ToolResponse)
    assert resp.result == "RAN {'SEEN': TRUE}!"


def test_async_tool_middleware_inside_running_loop():
    async def main():
        return _run_tool()
    resp = asyncio.run(main())
    assert resp.result == "RAN {'SEEN': TRUE}!"


def test_async_after_model_awaited():
    mgr = MiddlewareManager([_after_model])
    resp = mgr.run_after_model(ModelResponse(content="answer", model="m"))
    assert resp.content == "answer (checked)"
