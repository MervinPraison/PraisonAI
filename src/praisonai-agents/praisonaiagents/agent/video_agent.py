"""
VideoAgent - A specialized agent class for generating videos using AI models.
This class extends the base Agent class to provide specific functionality for video generation,
including support for different video models, sizes, durations, and polling workflow.

Follows the Agent() class patterns:
- Precedence Ladder: Instance > Config > Array > Dict > String > Bool > Default
- Lazy imports for LiteLLM (zero overhead until first use)
- Async-safe with both sync and async methods
- Multi-agent safe (no shared state)
"""
import base64
import os
import time
import logging
from praisonaiagents._logging import get_logger
from praisonaiagents.errors import PraisonAIError
import asyncio
import warnings
from dataclasses import dataclass, field
from typing import Optional, Any, Dict, Union, List, Generator

# Filter out Pydantic warning about fields
warnings.filterwarnings("ignore", "Valid config keys have changed in V2", UserWarning)

# ─────────────────────────────────────────────────────────────────────────────
# VideoConfig - Configuration dataclass following feature_configs.py patterns
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class VideoConfig:
    """
    Configuration for video generation settings.
    
    Follows the Precedence Ladder pattern:
    - Instance > Config > Array > Dict > String > Bool > Default
    
    Usage:
        # Simple string (model name)
        VideoAgent(llm="vertex_ai/veo-3.1-fast-generate-001")
        
        # Bool (enable/disable - uses default model)
        VideoAgent(video=True)  # Uses default model
        
        # Dict
        VideoAgent(video={"seconds": "8", "size": "1280x720"})
        
        # Config instance
        VideoAgent(video=VideoConfig(seconds="16", size="720x1280"))
    """
    # Video duration in seconds
    seconds: Optional[str] = "8"
    
    # Video dimensions (e.g., "720x1280", "1280x720")
    size: Optional[str] = None
    
    # Reference image for image-to-video or remix operations
    input_reference: Optional[Any] = None
    
    # Timeout for generation request (video generation can take minutes)
    timeout: int = 600
    
    # Optional API configuration (usually inherited from llm= param)
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    api_version: Optional[str] = None
    
    # Polling configuration for wait_for_completion
    poll_interval: int = 10  # seconds between status checks
    max_wait_time: int = 600  # maximum wait time in seconds
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for LiteLLM calls."""
        return {
            "seconds": self.seconds,
            "size": self.size,
            "input_reference": self.input_reference,
            "timeout": self.timeout,
            "api_base": self.api_base,
            "api_key": self.api_key,
            "api_version": self.api_version,
        }


class VideoProviderSetupError(ImportError, PraisonAIError):
    """The chosen video provider needs a package that is not installed."""


def google_setup_error(error: Exception) -> Optional[VideoProviderSetupError]:
    """The error to raise when LiteLLM cannot sign in to Vertex AI, else None.

    LiteLLM reports the missing package only as "No module named 'google'".
    """
    text = str(error)
    if "No module named 'google'" not in text and "No module named 'google.auth" not in text:
        return None
    return VideoProviderSetupError(
        "Vertex AI models need Google's sign-in package: pip install google-auth. "
        "Then set GOOGLE_APPLICATION_CREDENTIALS and VERTEXAI_PROJECT, or name "
        "another video model."
    )


# Options of Google's Veo API that LiteLLM only sends inside a "parameters" block.
_VEO_PARAMETERS = {
    "aspect_ratio": "aspectRatio",
    "generate_audio": "generateAudio",
    "negative_prompt": "negativePrompt",
    "person_generation": "personGeneration",
    "sample_count": "sampleCount",
    "seed": "seed",
    "storage_uri": "storageUri",
}


def _veo_parameters(options: Dict[str, Any]) -> Dict[str, Any]:
    """Veo's "parameters" block, from named options and from ``extra_body``."""
    found = {
        google_name: options[key]
        for name, google_name in _VEO_PARAMETERS.items()
        for key in (name, google_name)
        if options.get(key) is not None
    }
    for source in (options, options.get("extra_body")):
        block = source.get("parameters") if isinstance(source, dict) else None
        if isinstance(block, dict):
            found.update(block)
    return found


def _stored_elsewhere_error(error: Exception) -> Optional[ValueError]:
    """The error to raise when Veo wrote a video to Cloud Storage, else None.

    LiteLLM reports that only as "No base64 encoded video data found".
    """
    if "No base64 encoded video data" not in str(error):
        return None
    return ValueError(
        "Veo did not send this video: it is in the Cloud Storage folder that was "
        "given as storage_uri. Download it from there."
    )


def _veo_image(image: Any) -> Dict[str, Any]:
    """A picture in Veo's form: from a file path, a gs:// address, bytes or an open file."""
    if isinstance(image, dict):
        return image
    if isinstance(image, str) and image.startswith("gs://"):
        kind = "image/jpeg" if image.lower().endswith((".jpg", ".jpeg")) else "image/png"
        return {"gcsUri": image, "mimeType": kind}
    if isinstance(image, (str, os.PathLike)):
        with open(image, "rb") as f:
            data = f.read()
    elif isinstance(image, (bytes, bytearray)):
        data = bytes(image)
    else:
        if hasattr(image, "seek"):
            image.seek(0)
        data = image.read()
    kind = "image/jpeg" if data.startswith(b"\xff\xd8\xff") else "image/png"
    return {"bytesBase64Encoded": base64.b64encode(data).decode("ascii"), "mimeType": kind}


def veo_request_options(options: Dict[str, Any]) -> Dict[str, Any]:
    """Put Veo's own options where LiteLLM passes them on to Vertex AI.

    LiteLLM drops names such as ``aspect_ratio`` or ``last_frame`` without an
    error, but it sends ``parameters`` and ``instances`` from ``extra_body``.
    Options for any other provider come back unchanged.
    """
    model = str(options.get("model") or "")
    if not model.startswith("vertex_ai/") and options.get("custom_llm_provider") != "vertex_ai":
        return options
    options = dict(options)
    extra = dict(options.get("extra_body") or {})

    parameters = _veo_parameters(options)
    for name, google_name in _VEO_PARAMETERS.items():
        options.pop(name, None)
        options.pop(google_name, None)
    if parameters:
        options.pop("parameters", None)
        if int(parameters.get("sampleCount") or 1) > 1 and not parameters.get("storageUri"):
            raise ValueError(
                "sample_count above 1 needs storage_uri: every video is billed, "
                "but without a storage folder only the first can be downloaded."
            )
        extra["parameters"] = parameters
    duration = options.pop("duration", None)
    if duration is not None:
        options["seconds"] = str(duration)

    instance: Dict[str, Any] = {}
    last_frame = options.pop("last_frame", None)
    if last_frame is not None:
        instance["lastFrame"] = _veo_image(last_frame)
    references = options.pop("reference_images", None)
    if references:
        instance["referenceImages"] = [
            {"referenceType": "asset", **item, "image": _veo_image(item["image"])}
            if isinstance(item, dict) and "image" in item
            else {"referenceType": "asset", "image": _veo_image(item)}
            for item in references
        ]
    if isinstance(extra.get("instances"), dict):
        instance.update(extra["instances"])
    if instance:
        # LiteLLM leaves the first frame out when "instances" is given.
        first_frame = options.pop("input_reference", None)
        if first_frame is not None and "image" not in instance:
            instance["image"] = _veo_image(first_frame)
        extra["instances"] = instance
    elif isinstance(options.get("input_reference"), (str, os.PathLike, bytes)):
        options["input_reference"] = _veo_image(options["input_reference"])

    if extra:
        options["extra_body"] = extra
    return options


# ─────────────────────────────────────────────────────────────────────────────
# VideoAgent Class - Agent-centric video generation
# ─────────────────────────────────────────────────────────────────────────────

class VideoAgent:
    """
    A specialized agent for generating videos using AI models.
    
    This agent provides a simple, agent-centric interface for video generation
    with support for multiple providers (Google Veo on Vertex AI, RunwayML, Replicate, fal, DashScope).
    
    Supported Providers:
        - Vertex AI Veo 3.1 (uses GOOGLE_APPLICATION_CREDENTIALS and VERTEXAI_PROJECT/VERTEXAI_LOCATION):
            - vertex_ai/veo-3.1-generate-001        # GA Standard
            - vertex_ai/veo-3.1-fast-generate-001   # GA Fast (default)
            - vertex_ai/veo-3.1-lite-generate-001   # Lite (preview)
        - RunwayML: runwayml/gen4_turbo (requires input_reference)
        - With litellm 1.113 or newer, each with the provider's own model id and key:
            - replicate/<owner>/<model> (REPLICATE_API_KEY)
            - fal_ai/<model id> (FAL_AI_API_KEY)
            - dashscope/<wan model> (DASHSCOPE_API_KEY)
            - Provider fields (resolution, aspect_ratio, seed, ...) are passed straight
              through as kwargs to generate().

    OpenRouter: openrouter/<model> is accepted and its attribution headers are added,
    but LiteLLM (checked up to 1.115) has no video backend for it, so generate() raises
    ValueError.

    Switched off by the provider (naming one still sends the request, which fails):
        - openai/sora-2, openai/sora-2-pro (September 24, 2026)
        - azure/sora-2, azure/sora-2-pro (November 2, 2026)
        - gemini/veo-3.1-*-preview (October 22, 2026)
        - gemini/veo-2.0-generate-001 (Gemini API shutdown 30 Jun 2026)
        - gemini/veo-3.0-generate-preview, gemini/veo-3.0-fast-generate-preview
        - vertex_ai/veo-3.0-* (migrate to the veo-3.1 IDs above)

    Note on pricing: Gemini/Vertex Veo bill in USD per generated second via the paid
    API (charged only on success) and are a different meter from Flow UI credits — a
    Flow subscription cannot pay for API generations. See praison.ai/docs/video/gemini.

    Example:
        ```python
        from praisonaiagents import VideoAgent
        
        # Simple usage
        agent = VideoAgent(llm="vertex_ai/veo-3.1-fast-generate-001")
        video = agent.generate(prompt="A cat playing with yarn")
        
        # Wait for completion
        video = agent.start(
            prompt="A serene lake at sunset",
            wait=True,  # Wait for completion
            output="video.mp4"  # Save to file
        )
        
        # With config
        agent = VideoAgent(
            llm="vertex_ai/veo-3.1-generate-001",
            video=VideoConfig(seconds="8", size="1280x720")
        )
        ```
    """
    
    # Default model when none specified
    DEFAULT_MODEL = "vertex_ai/veo-3.1-fast-generate-001"
    
    def __init__(
        self,
        # Core identity (optional for VideoAgent)
        name: Optional[str] = None,
        instructions: Optional[str] = None,
        # LLM configuration - primary way to specify model
        llm: Optional[Union[str, Any]] = None,
        model: Optional[Union[str, Any]] = None,  # Alias for llm=
        # Connection/auth (kept separate per Agent pattern)
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        api_version: Optional[str] = None,
        # Video-specific configuration
        video: Optional[Union[bool, Dict, "VideoConfig"]] = None,
        # Output configuration
        verbose: Union[bool, int] = True,
        output: Optional[str] = None,  # Output preset
    ):
        """Initialize VideoAgent.
        
        Args:
            name: Agent name for identification
            instructions: Optional instructions (unused for video generation)
            llm: Model name string (e.g., "vertex_ai/veo-3.1-fast-generate-001")
            model: Alias for llm= parameter
            base_url: Custom API endpoint URL
            api_key: API key for the provider
            api_version: API version (for Azure)
            video: Video generation configuration. Accepts:
                - bool: True enables with defaults
                - dict: {"seconds": "8", "size": "1280x720"}
                - VideoConfig: Full configuration object
            verbose: Verbosity level for output
            output: Output preset ("silent", "verbose", etc.)
        """
        from ..utils.model_alias import resolve_model_connection
        given = llm if llm is not None else model
        llm, base_url, api_key = resolve_model_connection(
            llm, model, "VideoAgent", base_url, api_key, also_reads=("api_version",)
        )
        if isinstance(given, dict):
            api_version = api_version or given.get("api_version")
        
        # Store core identity
        self.name = name or "VideoAgent"
        self.instructions = instructions
        
        # Store the model name
        self.llm = llm or os.getenv('PRAISONAI_VIDEO_MODEL', self.DEFAULT_MODEL)
        
        # Store connection parameters (kept separate per Agent pattern)
        self.base_url = base_url
        self.api_key = api_key
        self.api_version = api_version
        
        # Resolve video configuration using Precedence Ladder
        self._video_config = self._resolve_video_config(video)
        
        # Output configuration
        self.verbose = verbose
        self._output_preset = output
        
        # Lazy load LiteLLM video module (zero overhead until first use)
        self._litellm_video = None
        self._litellm = None
        
        # Console for Rich output
        self._console = None
        
        # Configure logging
        self._configure_logging(verbose)
    
    def _resolve_video_config(self, video: Optional[Union[bool, Dict, VideoConfig]]) -> VideoConfig:
        """
        Resolve video parameter using Precedence Ladder.
        
        Precedence: Instance > Config > Array > Dict > String > Bool > Default
        """
        if video is None or video is True:
            return VideoConfig()
        elif video is False:
            return VideoConfig()
        elif isinstance(video, VideoConfig):
            return video
        elif isinstance(video, dict):
            return VideoConfig(**video)
        else:
            return VideoConfig()
    
    @property
    def console(self):
        """Lazily initialize Rich Console."""
        if self._console is None:
            from rich.console import Console
            self._console = Console()
        return self._console
    
    @property
    def video_module(self):
        """Lazy load litellm.videos module when needed."""
        if self._litellm_video is None:
            try:
                from litellm.videos import (
                    video_generation,
                    avideo_generation,
                    video_status,
                    avideo_status,
                    video_content,
                    avideo_content,
                    video_list,
                    avideo_list,
                    video_remix,
                    avideo_remix,
                )
                import litellm
                
                # Disable LiteLLM telemetry and debug logging
                litellm.telemetry = False
                
                self._litellm_video = {
                    "video_generation": video_generation,
                    "avideo_generation": avideo_generation,
                    "video_status": video_status,
                    "avideo_status": avideo_status,
                    "video_content": video_content,
                    "avideo_content": avideo_content,
                    "video_list": video_list,
                    "avideo_list": avideo_list,
                    "video_remix": video_remix,
                    "avideo_remix": avideo_remix,
                }
                self._litellm = litellm
                
            except ImportError:
                raise ImportError(
                    "litellm is required for video generation. "
                    "Please install with: pip install litellm"
                )
        return self._litellm_video
    
    def _configure_logging(self, verbose: Union[bool, int]) -> None:
        """Configure logging levels based on verbose setting."""
        if isinstance(verbose, int) and verbose >= 10:
            # Debug mode
            get_logger("litellm").setLevel(logging.DEBUG)
        else:
            # Suppress debug logging
            get_logger("litellm").setLevel(logging.WARNING)
            get_logger("httpx").setLevel(logging.WARNING)
            get_logger("httpcore").setLevel(logging.WARNING)
    
    def _get_model_params(self) -> Dict[str, Any]:
        """Build parameters for LiteLLM video calls."""
        params = {"model": self.llm}
        if self.api_key:
            params["api_key"] = self.api_key
        if self.base_url:
            params["api_base"] = self.base_url
        if self.api_version:
            params["api_version"] = self.api_version
        headers = self._provider_headers()
        if headers:
            params["extra_headers"] = headers
        return params

    # Models with a working LiteLLM video backend, surfaced in the error
    # message when a provider has no video route (e.g. xai/grok-imagine-video-*).
    SUPPORTED_MODEL_HINTS = (
        "vertex_ai/veo-3.1-fast-generate-001",
        "runwayml/gen4_turbo",
    )

    def _raise_if_unsupported_video_backend(self, error: Exception) -> None:
        """Re-raise LiteLLM 'not supported' video errors with a clear message.

        LiteLLM's cost/model catalogue lists chat-priced ids (e.g.
        ``xai/grok-imagine-video-1.5``) that have no video-generation backend,
        so ``video_generation()`` fails with ``... is not supported for <provider>``.
        Turn that opaque provider error into an actionable ValueError naming
        models that do have a video route. Any other error is left untouched.
        """
        # Match LiteLLM's specific missing-backend phrasing
        # ("video generation is not supported for <provider>") so a working
        # backend rejecting a bad request (e.g. "video size is not supported")
        # is NOT misclassified as a missing backend and left to propagate.
        setup_error = google_setup_error(error)
        if setup_error:
            raise setup_error from error
        message = str(error).lower()
        if "video generation is not supported" in message:
            supported = ", ".join(self.SUPPORTED_MODEL_HINTS)
            raise ValueError(
                f"'{self.llm}' has no LiteLLM video-generation backend "
                f"(it may be listed for chat pricing only). "
                f"Use a supported video model, e.g.: {supported}"
            ) from error

    def _provider_headers(self) -> Dict[str, str]:
        """Optional attribution headers for gateway providers.

        OpenRouter recommends sending HTTP-Referer and X-Title so requests
        show up under your app in the OpenRouter dashboard. These mirror the
        chat gateway (praisonai/llm/gateways.py) and are only added for
        openrouter/ models to keep other providers untouched.
        """
        model = self.llm if isinstance(self.llm, str) else ""
        if not model.startswith("openrouter/"):
            return {}
        return {
            "HTTP-Referer": os.getenv("OPENROUTER_REFERER", "https://praison.ai"),
            "X-Title": os.getenv("OPENROUTER_APP_TITLE", "PraisonAI"),
        }

    def _job_params(self, kwargs: Dict[str, Any], video_id: Optional[str] = None) -> Dict[str, Any]:
        """Add this agent's key and endpoint to a call about an existing video.

        generate() sends them, so polling and downloading must too. They go only
        to the agent's own provider: a video id can name another one.
        """
        config = self._video_config
        connection = {
            "api_key": config.api_key or self.api_key,
            "api_base": config.api_base or self.base_url,
            "api_version": config.api_version or self.api_version,
        }
        connection = {k: v for k, v in connection.items() if v}
        if not connection:
            return kwargs
        from litellm import get_llm_provider
        from litellm.types.videos.utils import decode_video_id_with_provider

        try:
            own = get_llm_provider(model=self.llm, api_base=connection.get("api_base"))[1]
        except Exception:  # a model LiteLLM cannot place: the caller names the provider
            return kwargs
        target = kwargs.get("custom_llm_provider")
        if not target and video_id:
            target = decode_video_id_with_provider(video_id).get("custom_llm_provider")
        if target and target != own:
            return kwargs
        return {"custom_llm_provider": own, **connection, **kwargs}
    
    # ─────────────────────────────────────────────────────────────────────────
    # Core Video Operations (5 operations, sync + async)
    # ─────────────────────────────────────────────────────────────────────────
    
    def generate(
        self,
        prompt: str,
        seconds: Optional[str] = None,
        size: Optional[str] = None,
        input_reference: Optional[Any] = None,
        **kwargs
    ) -> Any:
        """
        Generate a video from a text prompt.
        
        Args:
            prompt: Text description of the desired video
            seconds: Video duration (e.g., "8", "16"). Defaults to config value.
            size: Video dimensions (e.g., "720x1280"). Defaults to config value.
            input_reference: Reference image for image-to-video (first-frame) generation
            **kwargs: Additional provider-specific parameters, forwarded to LiteLLM.
                For vertex_ai/ models these Veo names work too. An <image>, also
                for input_reference, is a file path, a gs:// address, bytes, an
                open file or Google's own dict:
                - last_frame=<image>          # with input_reference= as first frame
                - reference_images=[<image>]  # up to 3 reference images
                - aspect_ratio="9:16"         # size= wins when both are given
                - generate_audio, negative_prompt, person_generation,
                  seed, storage_uri (a gs:// folder; download the videos from
                  there), sample_count (each video is billed; above 1 it needs
                  storage_uri)
            
        Returns:
            VideoObject with id, status, and metadata
            
        Example:
            ```python
            video = agent.generate(
                prompt="A cat playing with yarn",
                seconds="8",
                size="1280x720"
            )
            print(f"Video ID: {video.id}")
            print(f"Status: {video.status}")

            # Veo 3.1 first + last frame interpolation (via kwargs passthrough)
            veo = VideoAgent(llm="vertex_ai/veo-3.1-generate-001")
            veo.generate(
                prompt="Sunrise timelapse",
                input_reference="first.png",  # first frame
                last_frame="last.png",        # last frame (Veo 3.1)
            )
            ```
        """
        # Merge config with kwargs
        config = self._video_config.to_dict()
        if seconds:
            config["seconds"] = seconds
        if size:
            config["size"] = size
        if input_reference:
            config["input_reference"] = input_reference
        config.update(kwargs)
        
        # Remove None values
        config = {k: v for k, v in config.items() if v is not None}
        
        # Get model parameters
        params = self._get_model_params()
        params["prompt"] = prompt
        params.update(config)
        
        # Remove internal config keys
        params.pop("poll_interval", None)
        params.pop("max_wait_time", None)
        
        from rich.progress import Progress, SpinnerColumn, TextColumn
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True
        ) as progress:
            try:
                task = progress.add_task(f"[cyan]Generating video with {self.llm}...", total=None)
                response = self.video_module["video_generation"](**veo_request_options(params))
                progress.update(task, completed=True)
                return response
            except Exception as e:
                self._raise_if_unsupported_video_backend(e)
                if self.verbose:
                    from ..secrets import redact_outbound
                    self.console.print(f"[red]Error generating video: {redact_outbound(str(e))}[/red]")
                raise
    
    async def agenerate(
        self,
        prompt: str,
        seconds: Optional[str] = None,
        size: Optional[str] = None,
        input_reference: Optional[Any] = None,
        **kwargs
    ) -> Any:
        """Async version of generate()."""
        config = self._video_config.to_dict()
        if seconds:
            config["seconds"] = seconds
        if size:
            config["size"] = size
        if input_reference:
            config["input_reference"] = input_reference
        config.update(kwargs)
        config = {k: v for k, v in config.items() if v is not None}
        
        params = self._get_model_params()
        params["prompt"] = prompt
        params.update(config)
        params.pop("poll_interval", None)
        params.pop("max_wait_time", None)
        
        try:
            return await self.video_module["avideo_generation"](**veo_request_options(params))
        except Exception as e:
            self._raise_if_unsupported_video_backend(e)
            raise
    
    def status(self, video_id: str, **kwargs) -> Any:
        """
        Check the status of a video generation.
        
        Args:
            video_id: The video ID returned from generate()
            **kwargs: Additional parameters
            
        Returns:
            VideoObject with updated status
        """
        return self.video_module["video_status"](
            video_id=video_id, **self._job_params(kwargs, video_id)
        )
    
    async def astatus(self, video_id: str, **kwargs) -> Any:
        """Async version of status()."""
        return await self.video_module["avideo_status"](
            video_id=video_id, **self._job_params(kwargs, video_id)
        )
    
    def content(self, video_id: str, **kwargs) -> bytes:
        """
        Download the video content.
        
        Args:
            video_id: The video ID to download
            **kwargs: Additional parameters
            
        Returns:
            Raw video bytes (MP4 format)
        """
        try:
            return self.video_module["video_content"](
                video_id=video_id, **self._job_params(kwargs, video_id)
            )
        except Exception as e:
            if stored := _stored_elsewhere_error(e):
                raise stored from e
            raise
    
    async def acontent(self, video_id: str, **kwargs) -> bytes:
        """Async version of content()."""
        try:
            return await self.video_module["avideo_content"](
                video_id=video_id, **self._job_params(kwargs, video_id)
            )
        except Exception as e:
            if stored := _stored_elsewhere_error(e):
                raise stored from e
            raise
    
    def list(self, **kwargs) -> List[Any]:
        """
        List all videos for the current account.
        
        Note: Requires custom_llm_provider for some providers.
        
        Args:
            **kwargs: Additional parameters (e.g., custom_llm_provider="openai")
            
        Returns:
            List of VideoObject
        """
        return self.video_module["video_list"](**self._job_params(kwargs))
    
    async def alist(self, **kwargs) -> List[Any]:
        """Async version of list()."""
        return await self.video_module["avideo_list"](**self._job_params(kwargs))
    
    def remix(self, video_id: str, prompt: str, **kwargs) -> Any:
        """
        Remix/edit an existing video.
        
        Args:
            video_id: The ID of the completed video to remix
            prompt: New prompt describing the desired changes
            **kwargs: Additional parameters
            
        Returns:
            New VideoObject for the remixed video
        """
        return self.video_module["video_remix"](
            video_id=video_id,
            prompt=prompt,
            **self._job_params(kwargs, video_id)
        )
    
    async def aremix(self, video_id: str, prompt: str, **kwargs) -> Any:
        """Async version of remix()."""
        return await self.video_module["avideo_remix"](
            video_id=video_id,
            prompt=prompt,
            **self._job_params(kwargs, video_id)
        )
    
    # ─────────────────────────────────────────────────────────────────────────
    # Convenience Methods (following Agent.start()/run() patterns)
    # ─────────────────────────────────────────────────────────────────────────
    
    def wait_for_completion(
        self,
        video_id: str,
        poll_interval: Optional[int] = None,
        max_wait_time: Optional[int] = None,
        **kwargs
    ) -> Any:
        """
        Wait for video generation to complete.
        
        Args:
            video_id: The video ID to poll
            poll_interval: Seconds between status checks (default: 10)
            max_wait_time: Maximum wait time in seconds (default: 600)
            
        Returns:
            VideoObject with status "completed" or "failed"
            
        Raises:
            TimeoutError: If max_wait_time is exceeded
        """
        poll_interval = poll_interval or self._video_config.poll_interval
        max_wait_time = max_wait_time or self._video_config.max_wait_time
        
        start_time = time.time()

        from rich.progress import Progress, SpinnerColumn, TextColumn
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True
        ) as progress:
            task = progress.add_task("[cyan]Waiting for video...", total=None)
            
            while time.time() - start_time < max_wait_time:
                status_response = self.status(video_id, **kwargs)
                
                if status_response.status == "completed":
                    progress.update(task, completed=True)
                    if self.verbose:
                        self.console.print("[green]✓ Video generation completed![/green]")
                    return status_response
                elif status_response.status == "failed":
                    progress.update(task, completed=True)
                    if self.verbose:
                        self.console.print("[red]✗ Video generation failed[/red]")
                    return status_response
                
                progress.update(task, description=f"[cyan]Status: {status_response.status}...")
                time.sleep(poll_interval)
            
            raise TimeoutError(
                f"Video generation did not complete within {max_wait_time} seconds"
            )
    
    async def await_completion(
        self,
        video_id: str,
        poll_interval: Optional[int] = None,
        max_wait_time: Optional[int] = None,
        **kwargs
    ) -> Any:
        """Async version of wait_for_completion()."""
        poll_interval = poll_interval or self._video_config.poll_interval
        max_wait_time = max_wait_time or self._video_config.max_wait_time
        
        start_time = time.time()
        
        while time.time() - start_time < max_wait_time:
            status_response = await self.astatus(video_id, **kwargs)
            
            if status_response.status == "completed":
                return status_response
            elif status_response.status == "failed":
                return status_response
            
            await asyncio.sleep(poll_interval)
        
        raise TimeoutError(
            f"Video generation did not complete within {max_wait_time} seconds"
        )
    
    @staticmethod
    def _check_output(output: Optional[str], options: Dict[str, Any]) -> None:
        """Say before a video is billed that it cannot be saved to ``output``."""
        if output and _veo_parameters(options).get("storageUri"):
            raise ValueError(
                "Use output or storage_uri, not both: with storage_uri Veo writes "
                "the video to that folder and does not send it."
            )
    
    def start(
        self,
        prompt: str,
        wait: bool = True,
        output: Optional[str] = None,
        **kwargs
    ) -> Union[Any, bytes]:
        """
        Generate video with optional wait and file output.
        
        Beginner-friendly method that handles the full workflow:
        1. Generate video
        2. Wait for completion (if wait=True)
        3. Download and save to file (if output is specified)
        
        Args:
            prompt: Text description of the desired video
            wait: If True, wait for completion before returning
            output: Path to save the video file (e.g., "video.mp4")
            **kwargs: Additional parameters for generate()
            
        Returns:
            - If wait=False: VideoObject with initial status
            - If wait=True and output: bytes (video content)
            - If wait=True and no output: VideoObject with completed status
            
        Example:
            ```python
            # Full workflow with file output
            video = agent.start(
                prompt="A serene lake at sunset",
                wait=True,
                output="sunset.mp4"
            )
            
            # Just generate (don't wait)
            video = agent.start(
                prompt="A cat playing",
                wait=False
            )
            print(f"Video ID: {video.id}")  # Poll later with status()
            ```
        """
        # Step 1: Generate
        self._check_output(wait and output, kwargs)
        video = self.generate(prompt, **kwargs)
        
        if self.verbose:
            self.console.print(f"[cyan]Video ID: {video.id}[/cyan]")
            self.console.print(f"[cyan]Initial Status: {video.status}[/cyan]")
        
        if not wait:
            return video
        
        # Step 2: Wait for completion
        completed_video = self.wait_for_completion(video.id)
        
        if completed_video.status != "completed":
            return completed_video
        
        # Step 3: Download and optionally save
        if output:
            video_bytes = self.content(video.id)
            with open(output, "wb") as f:
                f.write(video_bytes)
            if self.verbose:
                self.console.print(f"[green]✓ Video saved to {output}[/green]")
            return video_bytes
        
        return completed_video
    
    async def astart(
        self,
        prompt: str,
        wait: bool = True,
        output: Optional[str] = None,
        **kwargs
    ) -> Union[Any, bytes]:
        """Async version of start()."""
        self._check_output(wait and output, kwargs)
        video = await self.agenerate(prompt, **kwargs)
        
        if not wait:
            return video
        
        completed_video = await self.await_completion(video.id)
        
        if completed_video.status != "completed":
            return completed_video
        
        if output:
            video_bytes = await self.acontent(video.id)
            with open(output, "wb") as f:
                f.write(video_bytes)
            return video_bytes
        
        return completed_video
    
    def run(self, prompt: str, **kwargs) -> Any:
        """
        Generate video silently (production use).
        
        Unlike start(), this method is always silent regardless of verbose setting.
        Use for programmatic/scripted usage.
        
        Args:
            prompt: Text description of the desired video
            **kwargs: Additional parameters
            
        Returns:
            VideoObject (does not wait for completion)
        """
        return self.generate(prompt, **kwargs)
    
    async def arun(self, prompt: str, **kwargs) -> Any:
        """Async version of run()."""
        return await self.agenerate(prompt, **kwargs)
    
    # ─────────────────────────────────────────────────────────────────────────
    # Utility Methods
    # ─────────────────────────────────────────────────────────────────────────
    
    def download(self, video_id: str, output: str) -> str:
        """
        Download a video to a file.
        
        Args:
            video_id: The video ID to download
            output: Path to save the video file
            
        Returns:
            Path to the saved file
        """
        video_bytes = self.content(video_id)
        with open(output, "wb") as f:
            f.write(video_bytes)
        if self.verbose:
            self.console.print(f"[green]✓ Video saved to {output}[/green]")
        return output
    
    async def adownload(self, video_id: str, output: str) -> str:
        """Async version of download()."""
        video_bytes = await self.acontent(video_id)
        with open(output, "wb") as f:
            f.write(video_bytes)
        return output
