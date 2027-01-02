"""Browser Launcher — Launch Chrome with extension for CLI automation.

Enables running browser agent from CLI without manual sidepanel interaction.
"""

import asyncio
import json
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger("praisonai.browser.launcher")

# Chromium first: branded Chrome ignores --load-extension since version 137.
_PROGRAM_NAMES = ("chromium-browser", "chromium", "chrome", "google-chrome", "google-chrome-stable")


def find_chrome_executable() -> Optional[str]:
    """Find a Chromium or Chrome program, preferring one that still takes --load-extension."""
    # BrowserLauncher looks up four of the names, in PATH on macOS and Windows too.
    return _find_chrome(_PROGRAM_NAMES[:4], desktop_path=True)


def _find_chrome(names: tuple = _PROGRAM_NAMES, desktop_path: bool = False) -> Optional[str]:
    """Search for ``names`` in PATH: on Linux, and on macOS and Windows if ``desktop_path``."""
    system = platform.system()
    
    if system == "Darwin":  # macOS
        # Chrome 137+ removed --load-extension for branded Chrome
        # Prioritize Chrome for Testing which still supports it
        home = os.path.expanduser("~")
        fixed = [
            # Chrome for Testing (supports --load-extension in Chrome 137+)
            os.path.join(home, ".praisonai/chrome-for-testing/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"),
            os.path.join(home, ".praisonai/chrome-for-testing/chrome-mac-x64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"),
            # Chromium also supports --load-extension
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            # Fallback to branded Chrome (--load-extension may not work on 137+)
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
        ]
    elif system == "Windows":
        fixed = [
            os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
            os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
            os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
        ]
        # An unset variable stays in the path, which would then be a relative one.
        fixed = [path for path in fixed if not path.startswith("%")]
    else:  # Linux
        fixed = [
            "/usr/bin/chromium-browser",
            "/usr/bin/chromium",
            "/snap/bin/chromium",
            "/usr/bin/google-chrome",
            "/usr/bin/google-chrome-stable",
        ]

    search_path = desktop_path or system not in ("Darwin", "Windows")
    found = [path for path in map(shutil.which, names if search_path else ()) if path]
    if system == "Darwin":
        # PATH goes after Chrome for Testing and Chromium, but before branded Chrome.
        candidates = [*fixed[:3], *found, *fixed[3:]]
    else:
        candidates = [*found, *fixed]
    return next((c for c in candidates if os.path.exists(c)), None)


def find_extension_path() -> Optional[str]:
    """Find the PraisonAI Chrome extension dist folder."""
    next_to_checkout = _source_folder().parent.parent
    return _first_extension(os.path.expanduser("~"), os.curdir, os.pardir, next_to_checkout)


def _source_folder() -> Path:
    """The ``src`` folder of the checkout that holds this package."""
    return Path(__file__).parent.parent.parent


def _first_extension(*bases) -> Optional[str]:
    """The first built extension below ``bases``. Each caller names its own folders."""
    for base in bases:
        candidate = os.path.join(base, "praisonai-chrome-extension", "dist")
        if os.path.isdir(candidate) and os.path.exists(os.path.join(candidate, "manifest.json")):
            return os.path.abspath(candidate)
    return None


def count_extensions(health: dict) -> int:
    """How many Chrome extensions the bridge's /health reply reports.

    ``connections`` also counts command line clients, so it is used only for
    older bridges that do not report ``extension_connections``.
    """
    extensions = health.get("extension_connections")
    return health.get("connections", 0) if extensions is None else extensions


INCOMPATIBLE_EXTENSION = (
    "The connected Chrome extension is not compatible with this bridge. "
    "Update the extension or use --engine cdp."
)


def extension_state(health: dict) -> str:
    """``none``, ``incompatible``, ``unverified`` or ``compatible`` for a /health reply.

    With several extensions the best one counts. A bridge that does not report
    the ``extensions`` list yet gives ``unverified``.
    """
    if count_extensions(health) < 1:
        return "none"
    listed = health.get("extensions")
    found = [e.get("compatibility") for e in listed if isinstance(e, dict)] if isinstance(listed, list) else []
    return next((s for s in ("compatible", "unverified", "incompatible") if s in found), "unverified")


class BrowserLauncher:
    """Launch Chrome with PraisonAI extension and run goals.
    
    Example:
        launcher = BrowserLauncher()
        result = launcher.run("Search for PraisonAI", start_url="https://google.com")
    """
    
    # Default persistent profile path
    DEFAULT_PROFILE_PATH = os.path.expanduser("~/.praisonai/browser_profile")
    
    def __init__(
        self,
        extension_path: Optional[str] = None,
        chrome_path: Optional[str] = None,
        server_port: int = 8765,
        model: str = "gpt-6-luna",
        max_steps: int = 20,
        verbose: bool = False,
        profile_path: Optional[str] = None,
        use_temp_profile: bool = False,
    ):
        """Initialize browser launcher.
        
        Args:
            extension_path: Path to extension dist folder
            chrome_path: Path to Chrome executable
            server_port: Port for WebSocket server
            model: LLM model to use
            max_steps: Maximum steps per session
            verbose: Enable verbose logging
            profile_path: Chrome profile path (default: ~/.praisonai/browser_profile)
            use_temp_profile: If True, use temp profile instead of persistent (deleted after run)
        """
        self.extension_path = extension_path or find_extension_path()
        self.chrome_path = chrome_path or find_chrome_executable()
        self.server_port = server_port
        self.model = model
        self.max_steps = max_steps
        self.verbose = verbose
        self.use_temp_profile = use_temp_profile
        
        # Default to persistent profile unless use_temp_profile is True
        if use_temp_profile:
            self.profile_path = None  # Will be set to temp dir later
        else:
            self.profile_path = profile_path or self.DEFAULT_PROFILE_PATH
        
        self._chrome_process: Optional[subprocess.Popen] = None
        self._server_process: Optional[subprocess.Popen] = None
        self._temp_profile: Optional[str] = None
        self._using_persistent_profile: bool = not use_temp_profile
        
        if not self.extension_path:
            raise ValueError(
                "Extension not found. Build it first with: "
                "cd praisonai-chrome-extension && npm run build"
            )
        
        if not self.chrome_path:
            raise ValueError(
                "Chrome/Chromium not found. Install Chrome or specify path with chrome_path."
            )
    
    def run(
        self,
        goal: str,
        start_url: str = "https://www.google.com",
        timeout: int = 120,
        headless: bool = False,
    ) -> dict:
        """Run browser agent with a goal.
        
        Args:
            goal: The task/goal to execute
            start_url: URL to start at
            timeout: Maximum time in seconds
            headless: Run in headless mode (experimental)
            
        Returns:
            dict with status and session info
        """
        try:
            return asyncio.run(self._run_async(goal, start_url, timeout, headless))
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
            return {"status": "interrupted", "goal": goal}
        finally:
            self._cleanup()
    
    async def _run_async(
        self,
        goal: str,
        start_url: str,
        timeout: int,
        headless: bool,
    ) -> dict:
        """Async implementation of run."""
        import websockets
        import aiohttp
        
        usable = ("compatible", "unverified")
        health_timeout = aiohttp.ClientTimeout(total=2)

        # Check if extension is already connected
        async def check_existing_connection():
            """Check if a usable extension is already connected to server."""
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(f"http://localhost:{self.server_port}/health", timeout=health_timeout) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            return extension_state(data) in usable
            except Exception:
                pass
            return False
        
        extension_already_connected = await check_existing_connection()
        
        if extension_already_connected:
            logger.info("Extension already connected, using existing Chrome")
        else:
            # Use persistent profile if specified, otherwise create temp profile
            if self.profile_path:
                # Create persistent profile directory if it doesn't exist
                os.makedirs(self.profile_path, exist_ok=True)
                profile_dir = self.profile_path
                self._using_persistent_profile = True
                logger.info(f"Using persistent profile: {profile_dir}")
            else:
                # Create temp profile for Chrome
                self._temp_profile = tempfile.mkdtemp(prefix="praisonai_chrome_")
                profile_dir = self._temp_profile
            
            # Launch Chrome with extension
            logger.info(f"Launching Chrome with extension: {self.extension_path}")
            chrome_args = [
                self.chrome_path,
                f"--load-extension={self.extension_path}",
                f"--disable-extensions-except={self.extension_path}",  # Critical: only load our extension
                f"--user-data-dir={profile_dir}",
                "--enable-extensions",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-default-apps",
                "--disable-popup-blocking",
                "--disable-translate",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
                "--disable-device-discovery-notifications",
                "--disable-features=HttpsUpgrades",
                start_url,
            ]
            
            if headless:
                chrome_args.insert(1, "--headless=new")
            
            self._chrome_process = subprocess.Popen(
                chrome_args,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        
        # Wait for extension to connect to server
        logger.info("Waiting for extension to connect...")
        import aiohttp
        
        async def wait_for_extension(max_wait=25):
            """Poll /health until a usable extension is connected; return the last state."""
            health_url = f"http://localhost:{self.server_port}/health"
            state = "none"
            start = time.time()
            while time.time() - start < max_wait:
                try:
                    async with aiohttp.ClientSession() as session:
                        async with session.get(health_url, timeout=health_timeout) as resp:
                            if resp.status == 200:
                                data = await resp.json()
                                logger.debug(f"Bridge health: {data}")
                                state = extension_state(data)
                                if state in usable:
                                    break
                except Exception:
                    pass
                await asyncio.sleep(0.5)
            return state

        # Give Chrome time to start, then wait for extension
        await asyncio.sleep(5)  # Initial Chrome startup
        state = await wait_for_extension()
        if state not in usable:
            error = INCOMPATIBLE_EXTENSION if state == "incompatible" else (
                f"No Chrome extension connected to the bridge on port {self.server_port} in time. "
                "Check that the bridge is running and the extension is loaded."
            )
            logger.error(error)
            return {"status": "error", "goal": goal, "error": error}

        # Connect to the bridge server and send goal
        ws_url = f"ws://localhost:{self.server_port}/ws"
        
        from ._bridge_auth import connect_to_bridge

        try:
            async with connect_to_bridge(ws_url, ping_interval=30) as ws:
                # Start session - server will broadcast to extension
                await ws.send(json.dumps({
                    "type": "start_session",
                    "goal": goal,
                    "model": self.model,
                    "max_steps": self.max_steps,
                }))
                
                start_time = time.time()
                session_id = None
                
                while time.time() - start_time < timeout:
                    try:
                        message = await asyncio.wait_for(ws.recv(), timeout=10)
                        data = json.loads(message)
                        
                        if data.get("type") == "status":
                            session_id = data.get("session_id")
                            status = data.get("status")
                            logger.info(f"Session {session_id}: {status}")
                            
                            if status in ("completed", "stopped", "failed"):
                                return {
                                    "status": status,
                                    "session_id": session_id,
                                    "goal": goal,
                                    "message": data.get("message", ""),
                                }
                        
                        elif data.get("type") == "action":
                            action = data.get("action")
                            if data.get("done"):
                                return {
                                    "status": "completed",
                                    "session_id": session_id,
                                    "goal": goal,
                                    "thought": data.get("thought", ""),
                                }
                            logger.info(f"Action: {action}")
                        
                        elif data.get("type") == "error":
                            logger.error(f"Error: {data.get('error')}")
                            return {
                                "status": "error",
                                "goal": goal,
                                "error": data.get("error"),
                            }
                    
                    except asyncio.TimeoutError:
                        continue
                
                return {
                    "status": "timeout",
                    "session_id": session_id,
                    "goal": goal,
                }
        
        except Exception as e:
            logger.error(f"Connection error: {e}")
            return {
                "status": "error",
                "goal": goal,
                "error": str(e),
            }
    
    def _cleanup(self):
        """Clean up Chrome process and temp profile (preserves persistent profiles)."""
        if self._chrome_process:
            try:
                self._chrome_process.terminate()
                self._chrome_process.wait(timeout=5)
            except Exception:
                try:
                    self._chrome_process.kill()
                except Exception:
                    pass
            self._chrome_process = None
        
        # Only delete temp profiles, preserve persistent profiles
        if self._temp_profile and os.path.exists(self._temp_profile) and not self._using_persistent_profile:
            try:
                shutil.rmtree(self._temp_profile)
            except Exception:
                pass
            self._temp_profile = None

