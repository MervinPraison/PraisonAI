"""
Session Title Auto-Generation - Generate descriptive titles for chat sessions.

Automatically creates concise, meaningful titles based on the first user-assistant
exchange in a conversation. Uses a lightweight model for fast generation.
"""

import asyncio
import logging
import sys
from typing import Optional
from ..llm.model_providers import default_auxiliary_model

logger = logging.getLogger(__name__)

__all__ = ["generate_title", "generate_title_async", "resolve_title_model"]


def _resolve_small_model(llm_model: Optional[str], primary_model: Optional[str]) -> str:
    """Resolve the auxiliary model for title generation.

    An explicit ``llm_model`` always wins. Otherwise the configured
    ``defaults.small_model`` is used, falling back to the primary model and
    finally to the historical ``gpt-4o-mini`` default so existing behaviour is
    preserved when nothing is configured. The default is resolved at call time
    so ``PRAISONAI_AUXILIARY_MODEL`` / ``OPENAI_MODEL_NAME`` set after import
    still take effect.
    """
    if llm_model:
        return llm_model
    default_small_model = default_auxiliary_model()
    try:
        from ..config.loader import get_small_model
        resolved = get_small_model(primary_model=primary_model, fallback=default_small_model)
        if resolved:
            return resolved
    except Exception:
        logger.debug("Could not read small_model from config; using %s",
                     primary_model or default_small_model, exc_info=True)
    return primary_model or default_small_model


resolve_title_model = _resolve_small_model  # public name for other PraisonAI packages (G-22); the private name stays


def _builtin_client(model: str):
    """The built-in OpenAI client for ``model``, or None when it needs litellm.

    ``import litellm`` takes seconds, and a short CLI run would pay it only for
    the title. The client serves the chat models that litellm's own data lists
    under OpenAI; every other name (``provider/model``, a bare Claude or Gemini
    name, a name litellm does not know) keeps the ``LLM`` route. So does a
    process that has litellm loaded, where there is nothing to save.
    """
    if "/" in model or "litellm" in sys.modules:
        return None
    from ..context.budgeter import litellm_model_info
    info = litellm_model_info(model) or {}
    if info.get("litellm_provider") != "openai" or info.get("mode") != "chat":
        return None
    from ..llm.openai_client import OpenAIClient
    try:
        return OpenAIClient()
    except ValueError:  # no key or base URL in the environment
        return None


async def _ask_client(client, model: str, prompt: str) -> Optional[str]:
    """One request through the built-in client; its usage is counted like any other."""
    try:
        response = await client.acreate_completion(
            [{"role": "user", "content": prompt}], model=model, temperature=None)
        client._track_token_usage(response, getattr(response, "model", None) or model)
        return response.choices[0].message.content
    finally:
        await client.async_client.close()


def generate_title(
    user_msg: str, 
    assistant_msg: str,
    llm_model: Optional[str] = None,
    timeout: float = 10.0,
    max_length: int = 60,
    primary_model: Optional[str] = None,
) -> str:
    """Generate a session title from the first exchange.
    
    Args:
        user_msg: First user message
        assistant_msg: First assistant response  
        llm_model: Model to use for title generation. When ``None``, resolves
            to ``defaults.small_model`` (config), then ``primary_model``, then
            a cheap built-in default.
        timeout: Timeout in seconds for generation
        max_length: Maximum title length in characters
        primary_model: The running agent's primary model, used as a fallback
            when no auxiliary/small model is configured.
        
    Returns:
        Generated title string, or fallback based on user message
        
    Examples:
        >>> title = generate_title(
        ...     "Help me debug this Python code",
        ...     "I'd be happy to help debug your Python code..."
        ... )
        >>> # Returns something like: "Python Code Debugging Help"
    """
    if max_length <= 0:
        return ""

    # Fallback title from user message if generation fails
    fallback_title = _create_fallback_title(user_msg, max_length)
    
    try:
        # Works with or without a running event loop (Issue #6238).
        from ..utils.async_bridge import run_coroutine_from_any_context
        return run_coroutine_from_any_context(generate_title_async(
            user_msg, assistant_msg, llm_model, timeout, max_length,
            primary_model=primary_model,
        ), timeout=None)
    except Exception:
        import logging
        logging.getLogger(__name__).debug("Title generation failed", exc_info=True)
        return fallback_title


async def generate_title_async(
    user_msg: str,
    assistant_msg: str, 
    llm_model: Optional[str] = None,
    timeout: float = 10.0,
    max_length: int = 60,
    primary_model: Optional[str] = None,
) -> str:
    """Async version of generate_title.
    
    Args:
        user_msg: First user message
        assistant_msg: First assistant response
        llm_model: Model to use for title generation. When ``None``, resolves
            to ``defaults.small_model`` (config), then ``primary_model``, then
            a cheap built-in default.
        timeout: Timeout in seconds for generation
        max_length: Maximum title length in characters
        primary_model: The running agent's primary model, used as a fallback
            when no auxiliary/small model is configured.
        
    Returns:
        Generated title string, or fallback based on user message
    """
    if max_length <= 0:
        return ""

    fallback_title = _create_fallback_title(user_msg, max_length)
    
    try:
        # Create prompt for title generation
        prompt = f"""Generate a concise, descriptive title (3-8 words) for this conversation.

USER: {user_msg[:400]}
ASSISTANT: {assistant_msg[:400]}

Return ONLY the title text, no quotes, no explanation."""
        
        # Resolve the auxiliary/small model (config small_model -> primary -> default)
        resolved_model = _resolve_small_model(llm_model, primary_model)

        # Built before the timeout starts: importing litellm can take seconds
        client = _builtin_client(resolved_model)
        if client is not None:
            request = _ask_client(client, resolved_model, prompt)
        else:
            from ..llm import LLM
            request = LLM(model=resolved_model).get_response_async(
                prompt=prompt, verbose=False, stream=False)
        
        # Generate with timeout
        try:
            response = await asyncio.wait_for(request, timeout=timeout)
            
            if response and isinstance(response, str):
                # Clean up the response
                title = response.strip().strip('"').strip("'")
                title = title.replace('\n', ' ').replace('\r', '')
                
                # Truncate if too long
                title = _truncate_title(title, max_length)
                
                # Return if non-empty
                if title and len(title.strip()) > 0:
                    return title
                    
        except asyncio.TimeoutError:
            # Title generation timed out
            pass
        except Exception:
            # Any other LLM error
            logger.debug("Title LLM call to %s failed; using fallback title",
                         resolved_model, exc_info=True)
            
    except ImportError:
        # LLM module not available
        pass
    except Exception:
        # Unexpected error
        logger.debug("Title generation failed; using fallback title", exc_info=True)
    
    return fallback_title


def _truncate_title(title: str, max_length: int) -> str:
    """Apply the character cap without using negative ellipsis slices."""
    if max_length <= 0:
        return ""
    if len(title) <= max_length:
        return title
    if max_length <= 3:
        return title[:max_length]
    return title[:max_length - 3] + "..."


def _create_fallback_title(user_msg: str, max_length: int) -> str:
    """Create a fallback title from the user message.
    
    Args:
        user_msg: User message to base title on
        max_length: Maximum length for the title
        
    Returns:
        Simple title based on user message
    """
    if not user_msg or not user_msg.strip():
        return _truncate_title("Chat Session", max_length)
    
    # Clean up the message
    clean_msg = user_msg.strip()
    
    # Remove common question words and make it more title-like
    clean_msg = clean_msg.replace('?', '')
    clean_msg = clean_msg.replace('!', '')
    
    # Take first sentence or reasonable chunk
    if '.' in clean_msg:
        clean_msg = clean_msg.split('.')[0]
    
    return _truncate_title(clean_msg or "Chat Session", max_length)
