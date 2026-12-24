"""
Pairing CLI commands for PraisonAI Gateway.

Provides commands to manage bot user pairing:
- list: Show all paired channels, or requests waiting for approval
- approve: Approve a pairing code  
- revoke: Revoke a paired channel
- clear: Clear all paired channels
"""

import logging
import os
import shlex
from typing import Optional

import typer

from praisonai_bot.gateway.pairing import PairingStore

logger = logging.getLogger(__name__)

app = typer.Typer(help="Manage bot user pairing")


@app.command("list")
def list_cmd(
    store_dir: Optional[str] = typer.Option(
        None, "--store-dir", help="Custom pairing store directory"
    ),
    pending: bool = typer.Option(False, "--pending", help="List requests waiting for approval"),
):
    """List all paired channels."""
    try:
        store = PairingStore(store_dir=store_dir)
        if pending:
            # Only a hash of each code is stored, so the code itself cannot be shown.
            requests = store.list_pending()
            for item in requests:
                typer.echo(f"{item['channel_type']}  {item['channel_id']!a}  {item['age_seconds']}s ago")
            where = f" --store-dir {shlex.quote(store_dir)}" if store_dir else ""
            typer.echo("Approve with the code shown in the chat: "
                       f"praisonai pairing approve <platform> <code>{where}"
                       if requests else "No pending pairing requests.")
            return
        paired = store.list_paired()
        
        if not paired:
            typer.echo("No paired channels found.")
            return
        
        typer.echo(f"Found {len(paired)} paired channels:\n")
        
        for channel in paired:
            # Format timestamp
            import datetime
            paired_time = datetime.datetime.fromtimestamp(channel.paired_at)
            
            typer.echo(f"Platform: {channel.channel_type}")
            typer.echo(f"Channel:  {channel.channel_id}")
            typer.echo(f"Paired:   {paired_time.strftime('%Y-%m-%d %H:%M:%S')}")
            if channel.label:
                typer.echo(f"Label:    {channel.label}")
            typer.echo()
            
    except Exception as e:
        typer.echo(f"Error listing paired channels: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def approve(
    platform: str = typer.Argument(..., help="Platform type (telegram, discord, slack, whatsapp)"),
    code: str = typer.Argument(..., help="8-character pairing code"),
    channel_id: Optional[str] = typer.Argument(None, help="Channel ID for the pairing (optional if code is bound)"),
    label: str = typer.Option("", "--label", help="Optional human-readable label for this pairing"),
    store_dir: Optional[str] = typer.Option(None, "--store-dir", help="Custom pairing store directory"),
):
    """Approve a pairing code.
    
    PLATFORM: Platform type (telegram, discord, slack, whatsapp)
    CODE: 8-character pairing code
    CHANNEL_ID: Optional channel ID (auto-resolved from bound code if omitted)
    """
    try:
        store = PairingStore(store_dir=store_dir)
        
        # Look up the pending entry for its channel_id metadata. Codes are
        # hashed at rest, so cross-process a pending entry may not expose the
        # raw code — fall back to matching the salted hash of the presented code.
        pending_pairings = store.list_pending()
        code_hash = store._hash(code)
        code_info = None
        for pairing in pending_pairings:
            if pairing.get('code') == code or pairing.get('code_hash') == code_hash:
                code_info = pairing
                break

        # Verify and pair (this consumes the code). verify_and_pair performs the
        # authoritative hash lookup + HMAC check + brute-force lockout, so a
        # missing pre-match is not itself fatal — trust its return value.
        success = store.verify_and_pair(
            code=code,
            channel_id=channel_id,
            channel_type=platform,
            label=label
        )

        if success:
            # Use the actual channel_id from the code info if channel_id was auto-resolved
            resolved_channel_id = (
                channel_id
                or (code_info.get('channel_id') if code_info else None)
                or 'unknown'
            )
            typer.echo(f"✅ Successfully paired {platform} channel {resolved_channel_id}")
            if label:
                typer.echo(f"   Label: {label}")
        else:
            typer.echo(f"❌ Failed to pair - invalid or expired code: {code}", err=True)
            raise typer.Exit(1)
            
    except Exception as e:
        typer.echo(f"Error approving pairing: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def revoke(
    platform: str = typer.Argument(..., help="Platform type (telegram, discord, slack, whatsapp)"),
    channel_id: str = typer.Argument(..., help="Channel ID to revoke"),
    store_dir: Optional[str] = typer.Option(None, "--store-dir", help="Custom pairing store directory"),
):
    """Revoke a paired channel.
    
    PLATFORM: Platform type (telegram, discord, slack, whatsapp)
    CHANNEL_ID: Channel ID to revoke
    """
    try:
        store = PairingStore(store_dir=store_dir)
        
        success = store.revoke(channel_id=channel_id, channel_type=platform)
        
        if success:
            typer.echo(f"✅ Revoked {platform} channel {channel_id}")
        else:
            typer.echo(f"❌ Channel not found: {platform}/{channel_id}", err=True)
            
    except Exception as e:
        typer.echo(f"Error revoking pairing: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def clear(
    confirm: bool = typer.Option(False, "--confirm", help="Skip confirmation prompt"),
    store_dir: Optional[str] = typer.Option(None, "--store-dir", help="Custom pairing store directory"),
):
    """Clear all paired channels."""
    if not confirm:
        if not typer.confirm('Are you sure you want to clear ALL paired channels?'):
            typer.echo("Cancelled.")
            return
    
    try:
        store = PairingStore(store_dir=store_dir)
        paired = store.list_paired()
        
        if not paired:
            typer.echo("No paired channels to clear.")
            return
        
        # Revoke each paired channel
        count = 0
        for channel in paired:
            if store.revoke(channel.channel_id, channel.channel_type):
                count += 1
        
        typer.echo(f"✅ Cleared {count} paired channels")
        
    except Exception as e:
        typer.echo(f"Error clearing paired channels: {e}", err=True)
        raise typer.Exit(1)


if __name__ == '__main__':
    app()
