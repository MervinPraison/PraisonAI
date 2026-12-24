"""Apply the project ``.env`` rule once, before this package first imports litellm.

litellm loads a ``.env`` while it is imported. Each subpackage that uses litellm
imports this module at its top. ``import praisonaiagents`` alone does not.
"""

from .config.project_env import load_litellm_env

load_litellm_env()
