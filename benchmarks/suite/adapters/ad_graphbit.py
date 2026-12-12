"""GraphBit adapter: footprint and import only.

GraphBit 0.6.8's OpenAI config (LlmConfig.openai(api_key, model)) has no base-URL
option and calls api.openai.com directly, so it cannot be pointed at the mock
server. Runtime workloads are reported as not applicable rather than run
against a different provider path.
"""
BASE_URL = None
IMPORT = "import graphbit"
_REASON = "GraphBit 0.6.8 cannot target a custom OpenAI base URL, so it cannot run against the mock"
UNSUPPORTED = {w: _REASON for w in ("cold", "first_task", "init", "single", "tool", "multistep",
                                     "multiagent", "history", "concurrent", "soak", "tokens")}


def do_import():
    import graphbit  # noqa: F401
