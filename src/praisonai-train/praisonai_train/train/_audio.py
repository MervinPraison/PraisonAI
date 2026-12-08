"""Audio helpers shared by the audio tasks (``speech``, ``tts``).

Audio is read with soundfile and resampled with scipy, so no FFmpeg or
torchcodec is needed; an undecoded datasets ``Audio(decode=False)`` cell,
a decoded one, a file path or a torchcodec decoder all work.
"""
from __future__ import annotations

import io
import os
from typing import Mapping, Optional


def load_waveform(value, sample_rate: int, audio_dir: Optional[str] = None):
    """A dataset audio cell as mono float32 at ``sample_rate``.

    Accepts ``{array, sampling_rate}``, ``{bytes, path}`` (an undecoded Audio
    column), a file path (relative to ``audio_dir``), or a decoder object
    with ``get_all_samples()``.
    """
    import numpy as np
    sr = None
    if isinstance(value, Mapping) and value.get("array") is not None:
        wav, sr = np.asarray(value["array"], dtype=np.float32), value.get("sampling_rate")
    elif hasattr(value, "get_all_samples"):
        s = value.get_all_samples()
        wav, sr = s.data.numpy().T, s.sample_rate
    else:
        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError("soundfile is needed to read audio files: "
                               "pip install soundfile scipy") from exc
        if isinstance(value, Mapping) and value.get("bytes"):
            src = io.BytesIO(value["bytes"])
        else:
            src = value.get("path") if isinstance(value, Mapping) else value
            if audio_dir and not os.path.isabs(str(src)) and not os.path.exists(str(src)):
                src = os.path.join(audio_dir, str(src))
        wav, sr = sf.read(src, dtype="float32")
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if not sr:
        raise ValueError("Audio has no sampling_rate.")
    if int(sr) != int(sample_rate):
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), int(sample_rate))
        wav = resample_poly(wav, int(sample_rate) // g, int(sr) // g).astype(np.float32)
    return wav


def codec_device(config: Mapping) -> str:
    """Where an audio codec runs: ``codec_device`` when set, else the GPU when
    there is one (as unsloth's notebooks do; encoding every clip is the slow
    part, and some CPU builds cannot run the codec convolutions), else cpu."""
    if config.get("codec_device"):
        return str(config["codec_device"])
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
