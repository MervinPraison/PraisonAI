"""
AudioAgent - A specialized agent class for audio processing using AI models.
Provides Text-to-Speech (TTS) and Speech-to-Text (STT/Transcription) capabilities.

Follows the Agent() class patterns:
- Precedence Ladder: Instance > Config > Array > Dict > String > Bool > Default
- Lazy imports for LiteLLM (zero overhead until first use)
- Async-safe with both sync and async methods
"""
import logging
import os
from ..llm.speech import DEFAULT_SPEECH_MODEL, aspeech, default_speech_model, speech
from ._media_agent_helpers import _MediaAgentHelpers
import warnings
from dataclasses import dataclass, field
from typing import Optional, Any, Dict, Union, BinaryIO
from pathlib import Path

# Filter out Pydantic warning about fields
warnings.filterwarnings("ignore", "Valid config keys have changed in V2", UserWarning)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# AudioConfig - Configuration dataclass following feature_configs.py patterns
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AudioConfig:
    """
    Configuration for audio processing settings.
    
    Follows the Precedence Ladder pattern:
    - Instance > Config > Array > Dict > String > Bool > Default
    """
    # TTS settings
    voice: Optional[str] = "alloy"
    speed: float = 1.0
    response_format: str = "mp3"  # mp3, opus, aac, flac, wav, pcm
    
    # STT settings
    language: Optional[str] = None
    temperature: float = 0.0
    
    # Common settings
    timeout: int = 600
    
    # API configuration
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for LiteLLM calls."""
        return {
            "voice": self.voice,
            "speed": self.speed,
            "response_format": self.response_format,
            "language": self.language,
            "temperature": self.temperature,
            "timeout": self.timeout,
            "api_base": self.api_base,
            "api_key": self.api_key,
        }

# ─────────────────────────────────────────────────────────────────────────────
# AudioAgent Class - Agent-centric audio processing
# ─────────────────────────────────────────────────────────────────────────────

class AudioAgent(_MediaAgentHelpers):
    """
    A specialized agent for audio processing using AI models.
    
    Provides:
    - Text-to-Speech (TTS): Convert text to spoken audio
    - Speech-to-Text (STT): Transcribe audio to text
    
    TTS Providers:
        - OpenAI: `openai/gpt-audio-1.5`
          (`openai/tts-1` and `openai/tts-1-hd` retire January 6, 2027)
        - Azure: `azure/tts-1`
        - Gemini: `gemini/gemini-3.8-flash-tts`
        - Vertex AI: `vertex_ai/gemini-2.5-flash-preview-tts`
        - ElevenLabs: `elevenlabs/eleven_multilingual_v2`
        - MiniMax: `minimax/speech-01`
    
    STT Providers:
        - OpenAI: `openai/gpt-transcribe`
          (`openai/whisper-1` is legacy; retires February 26, 2027)
        - Azure: `azure/whisper`
        - Groq: `groq/whisper-large-v3`
        - Deepgram: `deepgram/nova-2`
        - Gemini: `gemini/gemini-3.8-flash`
    
    Example:
        ```python
        from praisonaiagents import AudioAgent
        
        # Text-to-Speech
        agent = AudioAgent(llm="openai/gpt-audio-1.5")
        agent.speech("Hello world!", output="hello.mp3")
        
        # Speech-to-Text
        agent = AudioAgent(llm="openai/gpt-transcribe")
        text = agent.transcribe("audio.mp3")
        print(text)
        ```
    """
    
    # Default models
    DEFAULT_TTS_MODEL = DEFAULT_SPEECH_MODEL
    DEFAULT_STT_MODEL = "openai/gpt-transcribe"
    
    def __init__(
        self,
        # Core identity
        name: Optional[str] = None,
        instructions: Optional[str] = None,
        # LLM configuration
        llm: Optional[str] = None,
        model: Optional[str] = None,  # Alias for llm=
        # Connection/auth
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        # Audio-specific configuration
        audio: Optional[Union[bool, Dict, "AudioConfig"]] = None,
        # Output configuration
        verbose: Union[bool, int] = True,
    ):
        """Initialize AudioAgent.
        
        Args:
            name: Agent name for identification
            instructions: Optional instructions
            llm: Model name (e.g., "openai/gpt-audio-1.5", "openai/gpt-transcribe")
            model: Alias for llm= parameter
            base_url: Custom API endpoint URL
            api_key: API key for the provider
            audio: Audio configuration. Accepts:
                - bool: True enables with defaults
                - dict: {"voice": "alloy", "speed": 1.0}
                - AudioConfig: Full configuration object
            verbose: Verbosity level for output
        """
        from ..utils.model_alias import resolve_model_connection
        llm, base_url, api_key = resolve_model_connection(
            llm, model, "AudioAgent", base_url, api_key
        )
        
        self.name = name or "AudioAgent"
        self.instructions = instructions
        self.llm = llm  # Can be None - will use defaults based on method
        self.base_url = base_url
        self.api_key = api_key
        self._audio_config = self._resolve_audio_config(audio)
        self.verbose = verbose
        
        # Lazy load LiteLLM
        self._litellm = None
        self._console = None
        
        self._configure_logging(verbose)
    
    def _resolve_audio_config(self, audio: Optional[Union[bool, Dict, AudioConfig]]) -> AudioConfig:
        """Resolve audio parameter using Precedence Ladder."""
        if audio is None or audio is True or audio is False:
            return AudioConfig()
        elif isinstance(audio, AudioConfig):
            return audio
        elif isinstance(audio, dict):
            return AudioConfig(**audio)
        return AudioConfig()
    
    @property
    def litellm(self):
        """Lazy load litellm module when needed."""
        if self._litellm is None:
            try:
                import litellm
                litellm.telemetry = False
                litellm.success_callback = []
                self._litellm = litellm
            except ImportError:
                raise ImportError(
                    "litellm is required for audio processing. "
                    "Please install with: pip install litellm"
                )
        return self._litellm
    
    # ─────────────────────────────────────────────────────────────────────────
    # Text-to-Speech (TTS)
    # ─────────────────────────────────────────────────────────────────────────
    
    def _default_speech_model(self, kwargs: Dict[str, Any]) -> str:
        api_base = kwargs.get("base_url") or kwargs.get("api_base") or self.base_url
        return default_speech_model(
            api_base, self.DEFAULT_TTS_MODEL, kwargs.get("custom_llm_provider")
        )
    
    def speech(
        self,
        text: str,
        output: Optional[str] = None,
        voice: Optional[str] = None,
        speed: Optional[float] = None,
        response_format: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs
    ) -> Any:
        """
        Convert text to speech.
        
        Args:
            text: Text to convert to speech
            output: Path to save audio file (optional)
            voice: Voice to use (e.g., "alloy", "echo", "fable")
            speed: Speech speed (0.25 to 4.0)
            response_format: Audio format (mp3, opus, aac, flac, wav)
            model: Override model for this call
            **kwargs: Additional provider-specific parameters
            
        Returns:
            Audio response object with stream_to_file() method
            
        Example:
            ```python
            agent = AudioAgent(llm="openai/gpt-audio-1.5")
            agent.speech("Hello world!", output="hello.mp3")
            ```
        """
        # Resolve model
        model = model or self.llm or self._default_speech_model(kwargs)
        
        # Build params
        params = self._get_model_params(model)
        params["input"] = text
        params["voice"] = voice or self._audio_config.voice
        
        if speed is not None:
            params["speed"] = speed
        elif self._audio_config.speed != 1.0:
            params["speed"] = self._audio_config.speed
            
        if response_format:
            params["response_format"] = response_format
        elif self._audio_config.response_format != "mp3":
            params["response_format"] = self._audio_config.response_format
        
        params.update(kwargs)
        
        if self.verbose:
            self.console.print(f"[cyan]Generating speech with {model}...[/cyan]")
        
        response = speech(self.litellm, **params)
        
        if output:
            response.stream_to_file(Path(output))
            if self.verbose:
                self.console.print(f"[green]✓ Audio saved to {output}[/green]")
        
        return response
    
    async def aspeech(
        self,
        text: str,
        output: Optional[str] = None,
        voice: Optional[str] = None,
        speed: Optional[float] = None,
        response_format: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs
    ) -> Any:
        """Async version of speech()."""
        model = model or self.llm or self._default_speech_model(kwargs)
        
        params = self._get_model_params(model)
        params["input"] = text
        params["voice"] = voice or self._audio_config.voice
        
        if speed is not None:
            params["speed"] = speed
        elif self._audio_config.speed != 1.0:
            params["speed"] = self._audio_config.speed
            
        if response_format:
            params["response_format"] = response_format
        elif self._audio_config.response_format != "mp3":
            params["response_format"] = self._audio_config.response_format
        
        params.update(kwargs)
        
        response = await aspeech(self.litellm, **params)
        
        if output:
            response.stream_to_file(Path(output))
        
        return response
    
    # ─────────────────────────────────────────────────────────────────────────
    # Speech-to-Text (STT / Transcription)
    # ─────────────────────────────────────────────────────────────────────────

    def _transcription_options(
        self, model, language, temperature, use_config_temperature, kwargs
    ) -> Dict[str, Any]:
        """Build model-specific transcription options without changing async defaults."""
        options = {}
        selected_language = language or self._audio_config.language
        is_gpt_transcribe = model.rsplit("/", 1)[-1].startswith("gpt-transcribe")

        if is_gpt_transcribe:
            if selected_language and "languages" not in kwargs:
                options["languages"] = [selected_language]
            if "response_format" not in kwargs:
                options["response_format"] = "json"
            if temperature is not None or self._audio_config.temperature != 0.0:
                logger.warning("Ignoring temperature because %s does not support it", model)
        else:
            if selected_language:
                options["language"] = selected_language
            if temperature is not None:
                options["temperature"] = temperature
            elif use_config_temperature and self._audio_config.temperature != 0.0:
                options["temperature"] = self._audio_config.temperature

        options.update(kwargs)
        return options
    
    def transcribe(
        self,
        file: Union[str, BinaryIO],
        language: Optional[str] = None,
        temperature: Optional[float] = None,
        model: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Transcribe audio to text.
        
        Args:
            file: Path to audio file or file-like object
            language: Language code (e.g., "en", "es", "fr")
            temperature: Sampling temperature (0.0 to 1.0)
            model: Override model for this call
            **kwargs: Additional provider-specific parameters
            
        Returns:
            Transcribed text
            
        Example:
            ```python
            agent = AudioAgent(llm="openai/gpt-transcribe")
            text = agent.transcribe("audio.mp3")
            print(text)
            ```
        """
        model = model or self.llm or self.DEFAULT_STT_MODEL
        
        params = self._get_model_params(model)
        
        # Handle file input
        if isinstance(file, str):
            params["file"] = open(file, "rb")
        else:
            params["file"] = file
        
        params.update(self._transcription_options(
            model, language, temperature, True, kwargs
        ))
        
        if self.verbose:
            self.console.print(f"[cyan]Transcribing with {model}...[/cyan]")
        
        response = self.litellm.transcription(**params)
        
        # Close file if we opened it
        if isinstance(file, str):
            params["file"].close()
        
        text = response.text if hasattr(response, 'text') else str(response)
        
        if self.verbose:
            self.console.print(f"[green]✓ Transcription complete[/green]")
        
        return text
    
    async def atranscribe(
        self,
        file: Union[str, BinaryIO],
        language: Optional[str] = None,
        temperature: Optional[float] = None,
        model: Optional[str] = None,
        **kwargs
    ) -> str:
        """Async version of transcribe()."""
        model = model or self.llm or self.DEFAULT_STT_MODEL
        
        params = self._get_model_params(model)
        
        if isinstance(file, str):
            params["file"] = open(file, "rb")
        else:
            params["file"] = file
        
        params.update(self._transcription_options(
            model, language, temperature, False, kwargs
        ))
        
        response = await self.litellm.atranscription(**params)
        
        if isinstance(file, str):
            params["file"].close()
        
        return response.text if hasattr(response, 'text') else str(response)
    
    # ─────────────────────────────────────────────────────────────────────────
    # Convenience Methods
    # ─────────────────────────────────────────────────────────────────────────
    
    def say(self, text: str, output: str = "output.mp3", **kwargs) -> str:
        """
        Quick TTS - convert text and save to file.
        
        Args:
            text: Text to speak
            output: Output filename (default: output.mp3)
            
        Returns:
            Path to saved file
        """
        self.speech(text, output=output, **kwargs)
        return output
    
    async def asay(self, text: str, output: str = "output.mp3", **kwargs) -> str:
        """Async version of say()."""
        await self.aspeech(text, output=output, **kwargs)
        return output
    
    def listen(self, file: Union[str, BinaryIO], **kwargs) -> str:
        """
        Quick STT - transcribe audio file.
        
        Args:
            file: Audio file to transcribe
            
        Returns:
            Transcribed text
        """
        return self.transcribe(file, **kwargs)
    
    async def alisten(self, file: Union[str, BinaryIO], **kwargs) -> str:
        """Async version of listen()."""
        return await self.atranscribe(file, **kwargs)
