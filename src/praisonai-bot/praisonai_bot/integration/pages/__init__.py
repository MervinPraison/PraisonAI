"""Optional L3 dashboard pages for PraisonAI bot integration."""

# Import pages to register them with aiui
try:
    from . import automations, bot_health, workflow_runs  # noqa: F401 (registers the pages)
except ImportError:
    # Pages are optional and may not be available if aiui is not installed
    pass
