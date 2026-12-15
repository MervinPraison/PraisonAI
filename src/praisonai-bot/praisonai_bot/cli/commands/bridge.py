"""Manage a Session Bridge on the existing gateway, without a second listener."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    help="Route authenticated bot updates into an existing session.",
    no_args_is_help=True,
)


@app.callback()
def configure(
    ctx: typer.Context,
    config: str = typer.Option(..., "--config", "-c"),
    channel: str = typer.Option("slack", "--channel"),
):
    """Select a named channel from gateway.yaml."""
    from praisonai_bot.bridge.sources import gateway_route
    from praisonai_bot.gateway.server import WebSocketGateway

    try:
        path = Path(config)
        digest = hashlib.sha256(path.read_bytes()).digest()

        def check_policy():
            try:
                if hashlib.sha256(path.read_bytes()).digest() == digest:
                    return
            except OSError as exc:
                raise typer.BadParameter(
                    "Cannot recheck gateway configuration"
                ) from exc
            raise typer.BadParameter(
                "Gateway configuration changed. Restart the bridge worker."
            )

        cfg = WebSocketGateway.load_gateway_config(config)["channels"][channel]
        ctx.meta["check_policy"] = check_policy
        ctx.meta["channel"] = cfg
        ctx.obj = gateway_route(channel, cfg)
        check_policy()
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise typer.BadParameter(
            f"Check channel and bridge configuration ({type(exc).__name__})"
        ) from None


@app.command()
def status(ctx: typer.Context):
    """Show counts and any outstanding receipt. Never print queued text."""
    result = {"counts": ctx.obj.status(), "receipt": ctx.obj.receipt()}
    if blocker := ctx.obj.blocker():
        result["blocker"] = blocker
    typer.echo(json.dumps(result))


@app.command()
def pending(ctx: typer.Context, limit: int = typer.Option(20, min=1, max=100)):
    """Inspect pending source metadata without advancing the queue."""
    typer.echo(json.dumps(ctx.obj.pending(limit)))


@app.command()
def claim(
    ctx: typer.Context,
    session: str = typer.Option(..., "--session"),
    allow_text: bool = typer.Option(False, "--allow-text"),
):
    """Reserve a batch for trusted delivery into this exact host session."""
    if session != ctx.obj.session_id:
        raise typer.BadParameter("Host session does not match route")
    if ctx.obj.include_text and not allow_text:
        raise typer.BadParameter(
            "Untrusted message text requires --allow-text and a restricted host"
        )
    batch = ctx.obj.claim()
    typer.echo(json.dumps(asdict(batch) if batch else None))


@app.command()
def confirm(ctx: typer.Context, batch: str, turn: str):
    """Record verified host delivery after checking the receipt in the chat."""
    if not ctx.obj.confirm(batch, turn):
        raise typer.BadParameter("No matching outstanding receipt")
    typer.echo("sent")


@app.command()
def dismiss(
    ctx: typer.Context,
    batch: str,
    turn: str = typer.Option("", "--turn"),
    previous_route: bool = typer.Option(False, "--previous-route"),
):
    """After manual investigation, close a lost claim without replaying it."""
    if not sys.stdin.isatty() or not typer.confirm(
        "Close this unacknowledged batch as failed without resending?"
    ):
        raise typer.Abort()
    if not ctx.obj.dismiss(
        batch, confirmed=True, turn=turn or None, previous_route=previous_route
    ):
        raise typer.BadParameter("No matching unacknowledged batch")
    typer.echo("failed")


@app.command("test")
def probe(ctx: typer.Context):
    """Verify the connection and idle status without submitting any input."""

    async def check():
        async with ctx.obj.connect() as dest:
            return await dest.ready()

    if not asyncio.run(check()):
        typer.echo("busy or unattached")
        raise typer.Exit(1)
    typer.echo("ready")


@app.command()
def start(
    ctx: typer.Context,
    once: bool = typer.Option(False, "--once"),
    interval: int = typer.Option(5, min=1, max=3600),
):
    """Run the delivery worker. The existing gateway owns ingestion."""

    async def worker():
        async for result in ctx.obj.run(
            interval=interval, once=once, check_policy=ctx.meta["check_policy"]
        ):
            typer.echo(result)
            if (
                result
                in {
                    "uncertain",
                    "failed",
                    "unknown",
                    "unavailable",
                    "rejected",
                    "blocked",
                }
                and once
            ):
                raise typer.Exit(1)

    asyncio.run(worker())


@app.command()
def approve(
    ctx: typer.Context,
    message: str,
    reply_file: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
):
    """Preview an exact reply and require interactive confirmation in a trusted terminal."""
    from slack_sdk.web.async_client import AsyncWebClient

    bridge = ctx.obj
    parent = bridge.reply_target(message)
    text = reply_file.read_text(encoding="utf-8")
    typer.echo(
        json.dumps(
            {
                "workspace": bridge.workspace,
                "channel": bridge.channel,
                "thread_ts": parent,
                "text": text,
            }
        )
    )
    if (
        not sys.stdin.isatty()
        or not sys.stdout.isatty()
        or not typer.confirm("Send this exact Slack thread reply?")
    ):
        raise typer.Abort()
    ctx.meta["check_policy"]()
    client = AsyncWebClient(token=ctx.meta["channel"]["token"], retry_handlers=[])
    typer.echo(
        asyncio.run(
            bridge.approve(
                message,
                text,
                client=client,
                confirmed=True,
                check_policy=ctx.meta["check_policy"],
            )
        )
    )
