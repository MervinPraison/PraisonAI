"""
ImageAgent - A specialized agent class for generating images using AI models.
This class extends the base Agent class to provide specific functionality for image generation,
including support for different image models, sizes, and quality settings.
"""
import asyncio
import base64
from io import BytesIO
from pathlib import Path
from typing import Optional, Any, Dict, Union, List
from urllib.parse import urlsplit
from ..agent.agent import Agent
from ._image_result import ImageResult, _download
from pydantic import BaseModel, Field
import logging
from praisonaiagents._logging import get_logger
from praisonaiagents.secrets import redact_outbound
import warnings

logger = logging.getLogger(__name__)
# Filter out Pydantic warning about fields
warnings.filterwarnings("ignore", "Valid config keys have changed in V2", UserWarning)
# dall-e-2/dall-e-3 were retired by OpenAI on 2026-05-12; gpt-image-1 on 2026-10-23.
DEFAULT_IMAGE_MODEL = "gpt-image-2.5-flare"
_VARIATION_PROMPT = (
    "Create a variation of this image: the same subject and style, with a different composition."
)


def _upload(image: Any) -> Any:
    """Read a path, URL, data URI or base64 text into a file object, also in a list.

    Bytes, open files and ``pathlib.Path`` pass through.

    LiteLLM sends a plain string as it is, so the provider would get the path's
    text in place of the picture.
    """
    if isinstance(image, list):
        return [_upload(i) for i in image]
    if not isinstance(image, str):
        return image
    if image.startswith("data:"):
        return BytesIO(base64.b64decode(image.partition(",")[2]))
    is_url = image.lower().startswith(("http://", "https://"))
    try:
        file = BytesIO(_download(image) if is_url else Path(image).expanduser().read_bytes())
    except OSError:
        if is_url or len(image) < 100:  # too short for a picture: a wrong path
            raise
        try:
            return BytesIO(base64.b64decode(image, validate=True))
        except ValueError:
            pass
        raise
    file.name = Path(urlsplit(image).path if is_url else image).name or "image.png"
    return file


def _has_variations_api(model: str) -> bool:
    """Only dall-e-2 (on servers that still have it) and Topaz take variation requests."""
    return model.rsplit("/", 1)[-1] == "dall-e-2" or model.startswith("topaz/")


def _reject_markup(kwargs: Dict[str, Any]) -> None:
    """Fail loudly instead of sending a broken ``markup`` edit.

    LiteLLM only uploads ``image``/``mask`` as file parts; any ``markup`` value is
    either dropped or sent as a plain text field, so the edit would silently
    ignore the user's markup.
    """
    if kwargs.get("markup") is not None:
        raise ValueError(
            "'markup' is not supported through LiteLLM's image_edit yet (it is not "
            "uploaded as a file). Use 'mask' or call the OpenAI SDK's images.edit directly."
        )


class ImageGenerationConfig(BaseModel):
    """Configuration for image generation settings."""
    style: Optional[str] = Field(default=None, description="Style of the generated image (only sent when set)")
    response_format: str = Field(default="url", description="Format of the response (url or b64_json)")
    timeout: int = Field(default=600, description="Timeout in seconds for the API call")
    api_base: Optional[str] = Field(default=None, description="Optional API base URL")
    api_key: Optional[str] = Field(default=None, description="Optional API key")
    api_version: Optional[str] = Field(default=None, description="Optional API version (required for Azure dall-e-3)")
class ImageAgent(Agent):
    """
    A specialized agent for generating images using AI models.
    
    This agent extends the base Agent class with specific functionality for image generation,
    including support for different models, sizes, and quality settings.
    """
    
    def __init__(
        self,
        name: Optional[str] = None,
        role: Optional[str] = None,
        goal: Optional[str] = None,
        backstory: Optional[str] = None,
        instructions: Optional[str] = None,
        llm: Optional[Union[str, Any]] = None,
        style: Optional[str] = None,
        response_format: str = "url",
        timeout: int = 600,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        api_version: Optional[str] = None,
        verbose: Union[bool, int] = True,
        **kwargs
    ):
        """Initialize ImageAgent with parameters."""
        # Set default role and goal if not provided
        role = role or "Image Generation Assistant"
        goal = goal or "Generate high-quality images based on text descriptions"
        backstory = backstory or "I am an AI assistant specialized in generating images from textual descriptions"
        # Initialize the base agent
        super().__init__(
            name=name,
            role=role,
            goal=goal,
            backstory=backstory,
            instructions=instructions,
            llm=llm,
            **kwargs
        )
        from ..utils.model_alias import resolve_model_connection
        chosen = kwargs.get("model") if llm is None else llm
        image_model, api_base, api_key = resolve_model_connection(
            chosen, None, "ImageAgent", api_base or kwargs.get("base_url"), api_key,
            also_reads=("api_version",),
        )
        if isinstance(chosen, dict):
            api_version = api_version or chosen.get("api_version")
        # Store image generation configuration
        self.image_config = ImageGenerationConfig(
            style=style,
            response_format=response_format,
            timeout=timeout,
            api_base=api_base,
            api_key=api_key,
            api_version=api_version
        )
        
        # Only an explicit llm=/model= names an image model; the base Agent's chat default must not leak into image calls
        self._image_llm_set = image_model is not None

        # Lazy load litellm
        self._litellm = None
        # Configure logging based on verbose level
        self._configure_logging(verbose)
    def _configure_logging(self, verbose: Union[bool, int]) -> None:
        """Configure logging levels based on verbose setting."""
        # Only suppress logs if not in debug mode
        if not isinstance(verbose, bool) and verbose >= 10:
            # Enable detailed debug logging
            get_logger("asyncio").setLevel(logging.DEBUG)
            get_logger("selector_events").setLevel(logging.DEBUG)
            get_logger("litellm.utils").setLevel(logging.DEBUG)
            get_logger("litellm.main").setLevel(logging.DEBUG)
            if hasattr(self, 'litellm'):
                self.litellm.suppress_debug_messages = False
                self.litellm.set_verbose = True
            # Don't filter warnings in debug mode
            warnings.resetwarnings()
        else:
            # Suppress debug logging for normal operation
            get_logger("asyncio").setLevel(logging.WARNING)
            get_logger("selector_events").setLevel(logging.WARNING)
            get_logger("litellm.utils").setLevel(logging.WARNING)
            get_logger("litellm.main").setLevel(logging.WARNING)
            get_logger("httpx").setLevel(logging.WARNING)
            get_logger("httpcore").setLevel(logging.WARNING)
            if hasattr(self, 'litellm'):
                self.litellm.suppress_debug_messages = True
                self.litellm._logging._disable_debugging()
            # Suppress all warnings including Pydantic's
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            warnings.filterwarnings("ignore", category=UserWarning)
            warnings.filterwarnings("ignore", category=DeprecationWarning)
    @property
    def litellm(self):
        """Lazy load litellm module when needed."""
        if self._litellm is None:
            try:
                import litellm
                from litellm import image_generation
                
                # Quiet LiteLLM, but leave the callbacks that the user registered
                litellm._logging._disable_debugging()
                
                self._litellm = image_generation
                # Configure logging after litellm is loaded
                self._configure_logging(self.verbose)
            except ImportError:
                raise ImportError(
                    "litellm is required for image generation. "
                    "Please install it with: pip install litellm"
                )
        return self._litellm

    def _image_model(self, default: str) -> str:
        """Return the explicit ``llm=`` model name, else an image-capable ``default``."""
        if not self._image_llm_set:
            return default
        model_info = self.llm_model
        return model_info.model if hasattr(model_info, 'model') else str(model_info)

    def generate_image(self, prompt: str, **kwargs) -> ImageResult:
        """Generate an image based on the provided prompt."""
        # Merge default config with any provided kwargs
        config = self.image_config.dict(exclude_none=True)
        config.update(kwargs)
        
        model_name = self._image_model(DEFAULT_IMAGE_MODEL)
        
        # Use the model name in config
        config['model'] = model_name
        # Filter parameters based on the provider to avoid unsupported parameter errors
        custom_llm_provider = None
        try:
            import litellm
            _, custom_llm_provider, _, _ = litellm.get_llm_provider(model=model_name)
        except (ImportError, AttributeError, ValueError, TypeError, Exception) as e:
            # Log the specific error for debugging but continue with string-based fallback
            # Include generic Exception to catch provider-specific errors like BadRequestError
            logger.debug(f"Provider detection failed for model '{model_name}': {e}")
        
        if custom_llm_provider == "vertex_ai":
            # Vertex AI only supports 'n' and 'size' parameters for image generation
            supported_params = ['n', 'size', 'model']
            config = {k: v for k, v in config.items() if k in supported_params}
        elif custom_llm_provider == "gemini" or (custom_llm_provider is None and 'gemini' in model_name.lower()):
            # Gemini provider doesn't support response_format parameter
            # Apply this filter if provider is explicitly 'gemini' or as fallback for gemini models
            config.pop('response_format', None)
        elif custom_llm_provider == "openai":
            if config.get('response_format') == "url":
                # "url" is OpenAI's default for DALL-E and is rejected by models that
                # don't accept response_format (e.g. gpt-image), so don't send it
                config.pop('response_format', None)
            if 'dall-e-3' not in model_name.lower():
                # Only dall-e-3 accepts 'style'; other OpenAI image models reject it
                config.pop('style', None)
        from rich.progress import Progress, SpinnerColumn, TextColumn
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True
        ) as progress:
            try:
                # Add a task for image generation
                task = progress.add_task(f"[cyan]Generating image with {model_name}...", total=None)
                
                # Use litellm's image generation with parameter dropping enabled as safety net
                response = self.litellm(
                    prompt=prompt,
                    drop_params=True,
                    **config
                )
                
                # Mark task as complete
                progress.update(task, completed=True)
                return ImageResult(response)
            except Exception as e:
                error_msg = f"Error generating image: {redact_outbound(str(e))}"
                if self.verbose:
                    self.console.print(f"[red]{error_msg}[/red]")
                logger.error(error_msg)
                raise
    async def agenerate_image(self, prompt: str, **kwargs) -> ImageResult:
        """Offload the synchronous generation path to keep the event loop responsive."""
        return await asyncio.to_thread(self.generate_image, prompt, **kwargs)
    
    # Aliases for consistency with other agents
    def generate(self, prompt: str, **kwargs) -> ImageResult:
        """Alias for generate_image() - for consistency with VideoAgent/AudioAgent."""
        return self.generate_image(prompt, **kwargs)
    
    async def agenerate(self, prompt: str, **kwargs) -> ImageResult:
        """Async alias for generate_image()."""
        return await self.agenerate_image(prompt, **kwargs)

    def chat(self, prompt: str, **kwargs) -> Union[ImageResult, Dict[str, Any]]:
        """Generate an image from the prompt."""
        try:
            result = self.generate_image(prompt, **kwargs)
            if self.verbose:
                self.console.print(f"[green]Successfully generated image from prompt[/green]")
            return result
        except Exception as e:
            error_msg = f"Failed to generate image: {redact_outbound(str(e))}"
            if self.verbose:
                self.console.print(f"[red]{error_msg}[/red]")
            return {"error": str(e)}
    async def achat(
        self,
        prompt: str,
        temperature: float = 0.2,
        tools: Optional[List[Any]] = None,
        output_json: Optional[str] = None,
        output_pydantic: Optional[Any] = None,
        reasoning_steps: bool = False,
        **kwargs
    ) -> Union[ImageResult, Dict[str, Any]]:
        """Async chat method for image generation."""
        try:
            image_result = await self.agenerate_image(prompt, **kwargs)
            if self.verbose:
                self.console.print(f"[green]Successfully generated image from prompt[/green]")
            return image_result
        except Exception as e:
            error_msg = f"Failed to generate image: {redact_outbound(str(e))}"
            if self.verbose:
                self.console.print(f"[red]{error_msg}[/red]")
            return {"error": str(e)}

    def edit(
        self,
        image: str,
        prompt: str,
        mask: Optional[str] = None,
        n: int = 1,
        size: Optional[str] = None,
        **kwargs
    ) -> ImageResult:
        """
        Edit an existing image with a prompt.
        
        Args:
            image: Path or URL to the image to edit
            prompt: Description of the desired edits
            mask: Optional mask image (transparent areas will be edited)
            n: Number of images to generate
            size: Output image size
            **kwargs: Additional provider-specific parameters
            
        Returns:
            ImageResponse with edited image(s)
            
        Example:
            ```python
            agent = ImageAgent(llm="openai/gpt-image-2.5-flare")
            agent.edit("photo.png", "Add a sunset in the background").save("out.png")
            ```
        """
        try:
            import litellm
            litellm.telemetry = False
            
            _reject_markup(kwargs)
            model_name = self._image_model(DEFAULT_IMAGE_MODEL)
            
            config = {
                "model": model_name,
                "image": _upload(image),
                "prompt": prompt,
                "n": n,
            }
            if mask:
                config["mask"] = _upload(mask)
            if size:
                config["size"] = size
            if self.image_config.api_key:
                config["api_key"] = self.image_config.api_key
            if self.image_config.api_base:
                config["api_base"] = self.image_config.api_base
            if self.image_config.api_version:
                config["api_version"] = self.image_config.api_version
            
            config.update(kwargs)
            
            if self.verbose:
                self.console.print(f"[cyan]Editing image with {model_name}...[/cyan]")
            
            response = ImageResult(litellm.image_edit(**config))
            
            if self.verbose:
                self.console.print(f"[green]✓ Image edited successfully[/green]")
            
            return response
        except Exception as e:
            error_msg = f"Error editing image: {redact_outbound(str(e))}"
            if self.verbose:
                self.console.print(f"[red]{error_msg}[/red]")
            raise

    async def aedit(
        self,
        image: str,
        prompt: str,
        mask: Optional[str] = None,
        n: int = 1,
        size: Optional[str] = None,
        **kwargs
    ) -> ImageResult:
        """Offload the synchronous editing path to keep the event loop responsive."""
        return await asyncio.to_thread(self.edit, image, prompt, mask, n, size, **kwargs)

    def variation(
        self,
        image: str,
        n: int = 1,
        size: Optional[str] = None,
        **kwargs
    ) -> ImageResult:
        """
        Generate variations of an existing image.

        OpenAI switched off dall-e-2 and its variations endpoint on 2026-05-12, so
        the model is asked for them as an edit. Pass ``prompt=`` to say how the
        variations should differ. A server that still has dall-e-2, and Topaz, get
        a variation request when ``llm=`` names such a model.

        Args:
            image: Path or URL to the source image
            n: Number of variations to generate
            size: Output image size
            **kwargs: Additional provider-specific parameters
            
        Returns:
            ImageResponse with image variations
            
        Example:
            ```python
            agent = ImageAgent()
            result = agent.variation("original.png", n=3)
            ```
        """
        try:
            import litellm
            litellm.telemetry = False
            
            # A model given for this call decides the endpoint too
            model_name = kwargs.pop("model", None) or self._image_model(DEFAULT_IMAGE_MODEL)
            as_edit = not _has_variations_api(model_name)
            if as_edit:
                _reject_markup(kwargs)
                kwargs["prompt"] = kwargs.get("prompt") or _VARIATION_PROMPT
                if kwargs.get("mask"):
                    kwargs["mask"] = _upload(kwargs["mask"])
                if "gpt-image" in model_name:
                    kwargs.pop("response_format", None)  # rejected: these always return base64

            config = {
                "model": model_name,
                "image": _upload(image),
                "n": n,
            }
            if size:
                config["size"] = size
            if self.image_config.api_key:
                config["api_key"] = self.image_config.api_key
            if self.image_config.api_base:
                config["api_base"] = self.image_config.api_base
            if self.image_config.api_version:
                config["api_version"] = self.image_config.api_version
            
            config.update(kwargs)
            
            if self.verbose:
                self.console.print(f"[cyan]Generating variations with {model_name}...[/cyan]")
            
            response = ImageResult((litellm.image_edit if as_edit else litellm.image_variation)(**config))
            
            if self.verbose:
                self.console.print(f"[green]✓ Variations generated successfully[/green]")
            
            return response
        except Exception as e:
            error_msg = f"Error generating variations: {redact_outbound(str(e))}"
            if self.verbose:
                self.console.print(f"[red]{error_msg}[/red]")
            raise

    async def avariation(
        self,
        image: str,
        n: int = 1,
        size: Optional[str] = None,
        **kwargs
    ) -> ImageResult:
        """Offload the synchronous variation path to keep the event loop responsive."""
        return await asyncio.to_thread(self.variation, image, n, size, **kwargs)
