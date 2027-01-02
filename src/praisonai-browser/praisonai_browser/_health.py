"""Whether the bridge server or Chrome answers."""


async def is_up(url: str, timeout: float) -> bool:
    """True when *url* answers with status 200 within *timeout* seconds.

    For the services on ``localhost`` only: it applies no URL safety checks.
    """
    try:
        import aiohttp

        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
                return resp.status == 200
    except Exception:
        return False
