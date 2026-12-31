"""
Image Handler for CLI.

Provides two distinct image capabilities:
1. Image Description (Vision) - Analyze existing images using vision-capable LLMs
   Usage: praisonai "Describe this image" --image path/to/image.png

2. Image Generation - Generate new images from text prompts
   Usage: praisonai "A sunset over mountains" --image-generate
"""

import os
import base64
import logging
from dataclasses import dataclass
from typing import Any, Dict, Tuple, List, Optional
from urllib.parse import urlsplit
from .base import FlagHandler

logger = logging.getLogger(__name__)

# Supported image extensions for vision/description
SUPPORTED_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.svg', '.tiff'}

# Default vision-capable model. The ``openai/`` prefix lets LiteLLM resolve the
# provider even when its bundled model map does not list this id yet.
DEFAULT_VISION_MODEL = "openai/gpt-6-luna"

# Default image generation models
DEFAULT_IMAGE_GEN_MODEL = "gpt-image-2.5-flare"
SUPPORTED_IMAGE_GEN_MODELS = ['gpt-image-2.5-flare', 'gpt-image-2.6-flare', 'gpt-image-2.6-sunburst']
# Switched off by OpenAI in 2026.
_ENDED_IMAGE_GEN_MODELS = {
    'gpt-image-1', 'gpt-image-1-mini', 'gpt-image-1.5', 'chatgpt-image-latest', 'dall-e-2', 'dall-e-3'
}


def _resolve_image_gen_model(model: str) -> str:
    """Prefix bare OpenAI ``gpt-image-*`` models with ``openai/`` so LiteLLM
    resolves the provider even when ``LITELLM_LOCAL_MODEL_COST_MAP=True``."""
    if "/" not in model and model.lower().startswith("gpt-image"):
        return f"openai/{model}"
    return model


@dataclass(frozen=True)
class VisionResult:
    """Image description outcome for CLI callers that report structured status."""

    model: Optional[str] = None
    text: Optional[str] = None
    error: Optional[str] = None


class ImageHandler(FlagHandler):
    """
    Handler for --image flag (Image Description/Vision).
    
    Describes/analyzes existing images using vision-capable LLMs like GPT-6 Luna.
    This is for understanding what's IN an image, not generating new images.
    
    Example:
        praisonai "Describe this image" --image photo.png
        praisonai "What's in this image?" --image /path/to/image.jpg
        praisonai "Count the objects" --image image1.png,image2.png
    """
    
    @property
    def feature_name(self) -> str:
        return "image"
    
    @property
    def flag_name(self) -> str:
        return "image"
    
    @property
    def flag_help(self) -> str:
        return "Path to image file for vision-based description/analysis"
    
    def check_dependencies(self) -> Tuple[bool, str]:
        """Check if litellm is available for vision."""
        try:
            import praisonaiagents.agent  # noqa: F401  (applies the project .env rule before litellm loads a .env)
            import litellm
            return True, ""
        except ImportError:
            return False, "litellm not installed. Install with: pip install litellm"
    
    def validate_image_path(self, path: str) -> Tuple[bool, str]:
        """
        Validate that the image path is valid.
        
        Args:
            path: Path to the image file
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not path:
            return False, "No image path provided"
        
        # Check extension
        ext = os.path.splitext(path)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return False, f"Unsupported image format: {ext}. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        
        # Check if file exists (for local files)
        if not path.startswith(('http://', 'https://')):
            if not os.path.exists(path):
                return False, f"Image file not found: {path}"
        
        return True, ""
    
    def _encode_image_to_base64(self, image_path: str) -> str:
        """Encode a local image file to base64."""
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')
    
    def _get_image_mime_type(self, image_path: str) -> str:
        """Get MIME type based on file extension."""
        ext = os.path.splitext(image_path)[1].lower()
        mime_types = {
            '.png': 'image/png',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.gif': 'image/gif',
            '.webp': 'image/webp',
            '.bmp': 'image/bmp',
            '.svg': 'image/svg+xml',
            '.tiff': 'image/tiff',
        }
        return mime_types.get(ext, 'image/png')
    
    def _build_image_content(self, image_path: str) -> Dict[str, Any]:
        """Build image content for vision API."""
        if image_path.startswith(('http://', 'https://')):
            return {
                "type": "image_url",
                "image_url": {"url": image_path}
            }
        else:
            mime_type = self._get_image_mime_type(image_path)
            base64_data = self._encode_image_to_base64(image_path)
            return {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{base64_data}"}
            }
    
    def apply_to_agent_config(self, config: Dict[str, Any], flag_value: Any) -> Dict[str, Any]:
        """Apply image configuration to agent config."""
        if flag_value:
            if isinstance(flag_value, str):
                config["images"] = [flag_value]
            elif isinstance(flag_value, list):
                config["images"] = flag_value
            config["use_vision"] = True
        return config
    
    def _describe_images(self, prompt, image_paths, llm, subject, *, log_failure=False) -> VisionResult:
        if isinstance(llm, dict):
            model = llm.get("model", DEFAULT_VISION_MODEL)
        else:
            model = llm or DEFAULT_VISION_MODEL

        for path in image_paths:
            valid, message = self.validate_image_path(path)
            if not valid:
                return VisionResult(model=model, error=f"Error: {message}")

        available, message = self.check_dependencies()
        if not available:
            return VisionResult(model=model, error=f"Error: {message}")

        import praisonaiagents.agent  # noqa: F401  (installs the project .env policy)
        import litellm

        try:
            content = [{"type": "text", "text": prompt}]
            content.extend(self._build_image_content(path) for path in image_paths)
            response = litellm.completion(
                model=model,
                messages=[{"role": "user", "content": content}],
            )
            return VisionResult(model=model, text=response.choices[0].message.content)
        except Exception as exc:
            error = f"Error describing {subject}: {exc}"
            if log_failure:
                logger.error("%s", error)
            return VisionResult(model=model, error=error)

    def describe_image(self, prompt: str, image_path: str, llm=None) -> Optional[str]:
        """Describe one image and preserve the legacy string error format."""
        outcome = self._describe_images(prompt, [image_path], llm, "image", log_failure=True)
        return outcome.error if outcome.error is not None else outcome.text

    def describe_multiple_images(self, prompt: str, image_paths: List[str], llm=None) -> Optional[str]:
        """Describe several images and preserve the legacy string error format."""
        outcome = self._describe_images(prompt, image_paths, llm, "images", log_failure=True)
        return outcome.error if outcome.error is not None else outcome.text

    def execute_result(self, prompt: str, image_path: str, llm=None) -> VisionResult:
        """Describe images and distinguish provider or validation errors from answer text."""
        if not prompt:
            return VisionResult(error="Error: No prompt provided")
        if not image_path:
            return VisionResult(error="Error: No image path provided")
        if "," in image_path:
            paths = [path.strip() for path in image_path.split(",")]
            return self._describe_images(prompt, paths, llm, "images")
        return self._describe_images(prompt, [image_path], llm, "image")

    def execute(self, prompt: str = None, image_path: str = None, llm: str = None, **kwargs) -> str:
        """
        Execute image description (vision).
        
        Args:
            prompt: The prompt/question about the image
            image_path: Path to the image file (or comma-separated paths)
            llm: Optional vision-capable LLM model name
            
        Returns:
            Description of the image(s)
        """
        if not prompt:
            return "Error: No prompt provided"
        
        if not image_path:
            return "Error: No image path provided"
        
        # Handle multiple images (comma-separated)
        if ',' in image_path:
            paths = [p.strip() for p in image_path.split(',')]
            return self.describe_multiple_images(prompt, paths, llm)
        
        return self.describe_image(prompt, image_path, llm)


class ImageGenerateHandler(FlagHandler):
    """
    Handler for --image-generate flag (Image Generation).
    
    Generates NEW images from text prompts using GPT Image or similar models.
    This is for CREATING images, not analyzing existing ones.
    
    Example:
        praisonai "A sunset over mountains" --image-generate
        praisonai "A cat wearing a hat" --image-generate --llm gpt-image-2.6-sunburst
    """
    
    @property
    def feature_name(self) -> str:
        return "image_generate"
    
    @property
    def flag_name(self) -> str:
        return "image_generate"
    
    @property
    def flag_help(self) -> str:
        return "Generate an image from the text prompt"
    
    def check_dependencies(self) -> Tuple[bool, str]:
        """Check if ImageAgent is available."""
        try:
            import importlib.util
            if importlib.util.find_spec("praisonaiagents") is not None:
                return True, ""
            return False, "praisonaiagents not installed. Install with: pip install praisonaiagents"
        except ImportError:
            return False, "praisonaiagents not installed. Install with: pip install praisonaiagents"
    
    def apply_to_agent_config(self, config: Dict[str, Any], flag_value: Any) -> Dict[str, Any]:
        """Apply image generation configuration."""
        if flag_value:
            config["use_image_generation"] = True
        return config
    
    def generate_image(self, prompt: str, llm: str = None, output_path: str = None) -> Dict[str, Any]:
        """
        Generate an image from a text prompt.
        
        Args:
            prompt: Text description of the image to generate
            llm: Image generation model (gpt-image-2.5-flare, gpt-image-2.6-sunburst, etc.)
            output_path: Optional path to save the generated image
            
        Returns:
            Dict with image URL or path, or error message
        """
        available, msg = self.check_dependencies()
        if not available:
            return {"error": msg}
        
        from praisonaiagents import ImageAgent
        
        # Use provided model or default
        model = llm or DEFAULT_IMAGE_GEN_MODEL
        
        # Validate model is supported for generation (accept optional openai/ prefix)
        bare_model = model.split("/", 1)[1] if model.startswith("openai/") else model
        # A later ``gpt-image-*`` needs no entry here: OpenAI refuses a name that it does not have.
        # A server of the caller's own may still serve an ended name.
        base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or ""
        own_server = urlsplit(base_url).hostname not in (None, "api.openai.com")
        ended = bare_model in _ENDED_IMAGE_GEN_MODELS
        if not (own_server if ended else bare_model.startswith('gpt-image-')):
            return {
                "error": f"Invalid model: '{model}'. Supported image generation models: {', '.join(SUPPORTED_IMAGE_GEN_MODELS)}"
            }
        
        resolved_model = _resolve_image_gen_model(model)
        
        try:
            agent = ImageAgent(
                name="ImageGenerator",
                role="Image Generation Assistant",
                goal="Generate high-quality images from text descriptions",
                llm=resolved_model
            )
            
            result = agent.chat(prompt)
            
            # Save image if output path provided
            if output_path and isinstance(result, dict) and 'data' in result:
                self._save_image(result, output_path)
                result['saved_to'] = output_path
            
            return result
            
        except Exception as e:
            logger.error(f"Error generating image: {e}")
            return {"error": str(e)}
    
    def _save_image(self, result: Dict[str, Any], output_path: str) -> bool:
        """Save generated image to file."""
        try:
            if 'data' in result and len(result['data']) > 0:
                image_data = result['data'][0]
                
                if 'url' in image_data:
                    # Provider-returned URL: address checked and pinned.
                    from praisonaiagents.tools.url_safety import safe_fetch
                    response = safe_fetch(image_data['url'], timeout=60)
                    response.raise_for_status()
                    with open(output_path, 'wb') as f:
                        f.write(response.content)
                    return True
                elif 'b64_json' in image_data:
                    # Decode base64
                    import base64
                    img_bytes = base64.b64decode(image_data['b64_json'])
                    with open(output_path, 'wb') as f:
                        f.write(img_bytes)
                    return True
            return False
        except Exception as e:
            logger.error(f"Error saving image: {e}")
            return False
    
    def execute(self, prompt: str = None, llm: str = None, output_path: str = None, **kwargs) -> Dict[str, Any]:
        """
        Execute image generation.
        
        Args:
            prompt: Text description of the image to generate
            llm: Image generation model name
            output_path: Optional path to save the image
            
        Returns:
            Dict with generated image info or error
        """
        if not prompt:
            return {"error": "No prompt provided for image generation"}
        
        return self.generate_image(prompt, llm, output_path)
