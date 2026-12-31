"""
Audio Capabilities Module

Provides audio transcription and text-to-speech functionality via LiteLLM.
"""

from dataclasses import dataclass, field
from typing import Optional, Union, List, Any, BinaryIO, Dict

from ._request import call_kwargs


@dataclass
class TranscriptionResult:
    """Result from audio transcription."""
    text: str
    duration: Optional[float] = None
    language: Optional[str] = None
    segments: Optional[List[Dict[str, Any]]] = None
    words: Optional[List[Dict[str, Any]]] = None
    model: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SpeechResult:
    """Result from text-to-speech."""
    audio: bytes
    content_type: str = "audio/mpeg"
    model: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def save(self, path: str) -> str:
        """Save audio to file."""
        with open(path, 'wb') as f:
            f.write(self.audio)
        return path


def _hint_options(model: str, language: Optional[str], temperature: Optional[float]) -> Dict[str, Any]:
    """Language and temperature in the form ``model`` accepts.

    ``gpt-transcribe`` takes a ``languages`` list in place of ``language``, and
    has no use for the default temperature of 0.
    """
    options: Dict[str, Any] = {}
    is_gpt_transcribe = model.rsplit("/", 1)[-1].startswith("gpt-transcribe")
    if language:
        options.update({'languages': [language]} if is_gpt_transcribe else {'language': language})
    if temperature is not None and not (is_gpt_transcribe and temperature == 0):
        options['temperature'] = temperature
    return options


def _to_transcription(
    response: Any, model: str, language: Optional[str], metadata: Optional[Dict[str, Any]]
) -> TranscriptionResult:
    return TranscriptionResult(
        text=getattr(response, 'text', str(response)),
        duration=getattr(response, 'duration', None),
        language=getattr(response, 'language', language),
        segments=getattr(response, 'segments', None),
        words=getattr(response, 'words', None),
        model=model,
        metadata=metadata or {},
    )


def transcribe(
    audio: Union[str, bytes, BinaryIO],
    model: str = "gpt-transcribe",
    language: Optional[str] = None,
    prompt: Optional[str] = None,
    response_format: str = "json",
    temperature: float = 0.0,
    timestamp_granularities: Optional[List[str]] = None,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> TranscriptionResult:
    """
    Transcribe audio to text using LiteLLM.
    
    Args:
        audio: File path, bytes, or file-like object
        model: Model name (e.g., "gpt-transcribe", "deepgram/nova-2")
        language: ISO language code (e.g., "en", "es")
        prompt: Optional prompt to guide transcription
        response_format: "json", "text", "srt", "verbose_json", "vtt"
        temperature: Sampling temperature (0.0-1.0)
        timestamp_granularities: List of "word" and/or "segment"
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        metadata: Optional metadata for tracing (agent_id, session_id, etc.)
        
    Returns:
        TranscriptionResult with text and optional metadata
        
    Example:
        >>> result = transcribe("./audio.mp3")
        >>> print(result.text)
        
        >>> result = transcribe("./audio.mp3", model="deepgram/nova-2", language="en")
        >>> print(result.text)
    """
    import litellm
    
    # Handle file path
    file_obj = audio
    if isinstance(audio, str):
        file_obj = open(audio, 'rb')
    
    try:
        response = litellm.transcription(**call_kwargs(
            {
                'model': model,
                'file': file_obj,
                'timeout': timeout,
                **_hint_options(model, language, temperature),
            },
            {
                'prompt': prompt,
                'response_format': response_format,
                'timestamp_granularities': timestamp_granularities,
                'api_key': api_key,
                'api_base': api_base,
            },
            kwargs, metadata,
        ))
        return _to_transcription(response, model, language, metadata)
    finally:
        # Close file if we opened it
        if isinstance(audio, str) and hasattr(file_obj, 'close'):
            file_obj.close()


async def atranscribe(
    audio: Union[str, bytes, BinaryIO],
    model: str = "gpt-transcribe",
    language: Optional[str] = None,
    prompt: Optional[str] = None,
    response_format: str = "json",
    temperature: float = 0.0,
    timestamp_granularities: Optional[List[str]] = None,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> TranscriptionResult:
    """
    Async: Transcribe audio to text using LiteLLM.
    
    See transcribe() for full documentation.
    """
    import litellm
    from ._file_io import open_binary_file

    # Handle file path (opened off the event loop)
    file_obj = audio
    if isinstance(audio, str):
        file_obj = await open_binary_file(audio, open)
    
    try:
        response = await litellm.atranscription(**call_kwargs(
            {
                'model': model,
                'file': file_obj,
                'timeout': timeout,
                **_hint_options(model, language, temperature),
            },
            {
                'prompt': prompt,
                'response_format': response_format,
                'timestamp_granularities': timestamp_granularities,
                'api_key': api_key,
                'api_base': api_base,
            },
            kwargs, metadata,
        ))
        return _to_transcription(response, model, language, metadata)
    finally:
        if isinstance(audio, str) and hasattr(file_obj, 'close'):
            file_obj.close()


def _speech_kwargs(
    text, model, voice, response_format, speed, timeout, api_key, api_base, metadata, extra
) -> Dict[str, Any]:
    from praisonaiagents.llm.speech import default_speech_model

    return call_kwargs(
        {
            'model': model or default_speech_model(
                extra.get("base_url") or api_base,
                provider=extra.get("custom_llm_provider"),
                compatible="tts-1",
            ),
            'input': text,
            'voice': voice,
            'response_format': response_format,
            'speed': speed,
            'timeout': timeout,
        },
        {'api_key': api_key, 'api_base': api_base},
        extra,
        dict(metadata or {}),  # LiteLLM adds to it
    )


def _to_speech(
    response: Any, response_format: str, model: str, metadata: Optional[Dict[str, Any]]
) -> SpeechResult:
    return SpeechResult(
        audio=response.content if hasattr(response, 'content') else bytes(response),
        content_type=f"audio/{response_format}",
        model=model,
        metadata=metadata or {},
    )


def speech(
    text: str,
    model: Optional[str] = None,
    voice: str = "alloy",
    response_format: str = "mp3",
    speed: float = 1.0,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> SpeechResult:
    """
    Convert text to speech using LiteLLM.
    
    Args:
        text: Text to convert to speech
        model: Model name (default: "openai/gpt-audio-1.5")
        voice: Voice name (e.g., "alloy", "echo", "fable", "onyx", "nova", "shimmer")
        response_format: "mp3", "opus", "aac", "flac", "wav", "pcm"
        speed: Speed multiplier (0.25-4.0)
        timeout: Request timeout in seconds
        api_key: Optional API key override
        api_base: Optional API base URL override
        metadata: Optional metadata for tracing
        
    Returns:
        SpeechResult with audio bytes
        
    Example:
        >>> result = speech("Hello, world!")
        >>> result.save("output.mp3")
        
        >>> result = speech("Hello!", voice="nova", speed=1.2)
        >>> with open("output.mp3", "wb") as f:
        ...     f.write(result.audio)
    """
    import litellm
    from praisonaiagents.llm.speech import speech as _speech

    options = _speech_kwargs(
        text, model, voice, response_format, speed, timeout, api_key, api_base, metadata, kwargs
    )
    response = _speech(litellm, **options)
    return _to_speech(response, response_format, options['model'], metadata)


async def aspeech(
    text: str,
    model: Optional[str] = None,
    voice: str = "alloy",
    response_format: str = "mp3",
    speed: float = 1.0,
    timeout: float = 600.0,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> SpeechResult:
    """
    Async: Convert text to speech using LiteLLM.
    
    See speech() for full documentation.
    """
    import litellm
    from praisonaiagents.llm.speech import aspeech as _aspeech

    options = _speech_kwargs(
        text, model, voice, response_format, speed, timeout, api_key, api_base, metadata, kwargs
    )
    response = await _aspeech(litellm, **options)
    return _to_speech(response, response_format, options['model'], metadata)
