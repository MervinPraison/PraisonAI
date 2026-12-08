"""Audio codecs and per-family training formats for ``task: tts``.

Two small protocols keep model families apart:

* :class:`AudioCodec` turns a waveform into codec token ids and back
  (``sample_rate``, ``vocab_size``, ``frame_size``, ``encode``, ``decode``).
* :class:`TTSFormat` says how text, an optional speaker and the audio become
  one training example (input ids + labels), and how the model speaks a text
  for the round-trip eval.

``FORMATS`` maps a family to its format; ``pick_format`` chooses it from
``tts_format:`` or the model's name / ``model_type``. Families unsloth can
train but that are not built here yet are listed with what they still need, so
asking for one fails at once with a clear message.

Heavy imports happen inside functions: importing this module needs nothing.
"""
from __future__ import annotations

import io
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, runtime_checkable

logger = logging.getLogger(__name__)

INSTALL_HINT = "pip install 'praisonai-train[tts]'"
IGNORE = -100


@runtime_checkable
class AudioCodec(Protocol):
    sample_rate: int
    vocab_size: int   # codec ids are in [0, vocab_size)
    frame_size: int   # ids per audio frame; a decodable run is a multiple of it

    def encode(self, waveform) -> List[int]: ...

    def decode(self, ids: Sequence[int]): ...


@runtime_checkable
class TTSFormat(Protocol):
    family: str
    codec: Optional[str]     # name in CODECS, or None when the model holds its codec
    native: bool             # True: a processor builds the inputs (no causal-LM loader)
    lora_targets: Sequence[str]

    def build(self, ctx, text: str, speaker, waveform) -> Dict[str, Any]: ...

    def synthesize(self, ctx, model, text: str, speaker, **generate_kwargs): ...


@dataclass
class TTSContext:
    """What a format needs at build / synth time."""
    tokenizer: Any            # tokenizer (Orpheus) or processor (CSM)
    codec: Optional[AudioCodec]
    sample_rate: int
    train_on_text: bool = False


# -- SNAC (Orpheus) ---------------------------------------------------------
# SNAC 24 kHz has 3 codebooks at 1x, 2x and 4x the frame rate. Orpheus writes
# one frame as 7 ids in this order, position p offset by p * codebook_size.
def snac_interleave(levels: Sequence[Sequence[int]], size: int) -> List[int]:
    l0, l1, l2 = levels
    out: List[int] = []
    for i in range(min(len(l0), len(l1) // 2, len(l2) // 4)):
        frame = (l0[i], l1[2 * i], l2[4 * i], l2[4 * i + 1],
                 l1[2 * i + 1], l2[4 * i + 2], l2[4 * i + 3])
        out.extend(c + p * size for p, c in enumerate(frame))
    return out


def snac_deinterleave(ids: Sequence[int], size: int) -> List[List[int]]:
    """Inverse of :func:`snac_interleave`; a frame with an id in the wrong
    position block (an untrained model's output) is dropped."""
    l0: List[int] = []
    l1: List[int] = []
    l2: List[int] = []
    for f in range(len(ids) // 7):
        c = [ids[7 * f + p] - p * size for p in range(7)]
        if not all(0 <= x < size for x in c):
            continue
        l0.append(c[0])
        l1 += [c[1], c[4]]
        l2 += [c[2], c[3], c[5], c[6]]
    return [l0, l1, l2]


class SNACCodec:
    frame_size = 7

    def __init__(self, model_name: str = "hubertsiuzdak/snac_24khz", device: str = "cpu"):
        try:
            from snac import SNAC
        except ImportError as exc:
            raise RuntimeError(f"The snac package is needed for Orpheus: {INSTALL_HINT}") from exc
        self.model = SNAC.from_pretrained(model_name).eval().to(device)
        self.device = device
        self.sample_rate = int(self.model.sampling_rate)
        self.codebook_size = int(self.model.codebook_size)
        self.vocab_size = 7 * self.codebook_size

    def encode(self, waveform) -> List[int]:
        import torch
        x = torch.as_tensor(waveform, dtype=torch.float32).reshape(1, 1, -1).to(self.device)
        with torch.inference_mode():
            codes = self.model.encode(x)
        return snac_interleave([c[0].tolist() for c in codes], self.codebook_size)

    def decode(self, ids: Sequence[int]):
        import torch
        levels = snac_deinterleave(ids, self.codebook_size)
        if not levels[0]:
            return torch.zeros(0).numpy()
        codes = [torch.tensor(l, device=self.device).unsqueeze(0) for l in levels]
        with torch.inference_mode():
            return self.model.decode(codes).reshape(-1).float().cpu().numpy()


CODECS = {"snac": lambda cfg: SNACCodec(cfg.get("snac_model") or "hubertsiuzdak/snac_24khz",
                                         cfg.get("codec_device") or "cpu")}


def make_codec(name: str, config: Mapping) -> AudioCodec:
    name = config.get("tts_codec") or name
    if name not in CODECS:
        raise ValueError(f"tts_codec '{name}' is unknown. Known: {', '.join(sorted(CODECS))}.")
    return CODECS[name](config)


# -- formats ----------------------------------------------------------------
LLAMA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class OrpheusFormat:
    """Orpheus: a Llama LM over text tokens then SNAC ids.

    ``[SOH] text [EOT EOH] [SOA SOS] audio [EOS_speech EOA]``; ``speaker: text``
    when a speaker is given. Only the audio part is trained unless
    ``train_on_text``. Token ids can be overridden with ``tts_tokens:``.
    """
    start_of_human: int = 128259
    end_of_human: int = 128260
    start_of_ai: int = 128261
    end_of_ai: int = 128262
    start_of_speech: int = 128257
    end_of_speech: int = 128258
    end_of_text: int = 128009
    audio_offset: int = 128266

    family = "orpheus"
    codec = "snac"
    native = False
    lora_targets = LLAMA_TARGETS

    def prompt_ids(self, tokenizer, text: str, speaker=None) -> List[int]:
        if speaker not in (None, ""):
            text = f"{speaker}: {text}"
        return [self.start_of_human, *tokenizer.encode(text, add_special_tokens=True),
                self.end_of_text, self.end_of_human, self.start_of_ai, self.start_of_speech]

    def sequence(self, prompt: List[int], codec_ids: Sequence[int],
                 train_on_text: bool = False) -> Dict[str, List[int]]:
        ids = prompt + [self.audio_offset + c for c in codec_ids] + [self.end_of_speech, self.end_of_ai]
        labels = list(ids) if train_on_text else [IGNORE] * len(prompt) + ids[len(prompt):]
        return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}

    def build(self, ctx, text, speaker, waveform):
        return self.sequence(self.prompt_ids(ctx.tokenizer, text, speaker),
                             ctx.codec.encode(waveform), ctx.train_on_text)

    def audio_ids(self, generated: Sequence[int], codec: AudioCodec) -> List[int]:
        codes = [t - self.audio_offset for t in generated
                 if 0 <= t - self.audio_offset < codec.vocab_size]
        return codes[: len(codes) // codec.frame_size * codec.frame_size]

    def synthesize(self, ctx, model, text, speaker, **generate_kwargs):
        import torch
        ids = torch.tensor([self.prompt_ids(ctx.tokenizer, text, speaker)], device=model.device)
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             eos_token_id=self.end_of_speech, **generate_kwargs)
        return ctx.codec.decode(self.audio_ids(out[0, ids.shape[1]:].tolist(), ctx.codec))


class CsmFormat:
    """Sesame CSM: its own processor turns (speaker, text, audio) into inputs
    and labels (the Mimi codec lives inside the model)."""
    family = "csm"
    codec = None
    native = True
    lora_targets = LLAMA_TARGETS
    keys = ("input_ids", "attention_mask", "labels", "input_values", "input_values_cutoffs")

    @staticmethod
    def _turn(text, speaker, waveform=None):
        content = [{"type": "text", "text": text}]
        if waveform is not None:
            content.append({"type": "audio", "path": waveform})
        role = "0" if speaker in (None, "") else str(speaker)
        return [{"role": role, "content": content}]

    def build(self, ctx, text, speaker, waveform):
        out = ctx.tokenizer.apply_chat_template(
            self._turn(text, speaker, waveform), tokenize=True, return_dict=True,
            output_labels=True, audio_kwargs={"sampling_rate": ctx.sample_rate},
            common_kwargs={"return_tensors": "pt"})
        return {k: out[k][0] for k in self.keys if k in out}

    def synthesize(self, ctx, model, text, speaker, **generate_kwargs):
        inputs = ctx.tokenizer.apply_chat_template(
            self._turn(text, speaker), tokenize=True, return_dict=True).to(model.device)
        audio = model.generate(**inputs, output_audio=True, **generate_kwargs)
        return audio[0].float().cpu().numpy()


@dataclass(frozen=True)
class Unsupported:
    family: str
    needs: str


FORMATS: Dict[str, Any] = {
    "orpheus": OrpheusFormat,
    "csm": CsmFormat,
    "oute": Unsupported("oute", "the OuteTTS DAC codec and its word-timed prompt (outetts package)"),
    "spark": Unsupported("spark", "Spark-TTS BiCodec global + semantic tokens (SparkAudio repo)"),
    "llasa": Unsupported("llasa", "the XCodec2 codec (xcodec2 package) and Llasa's speech-token layout"),
}

# Name / model_type fragments that pick a family, first match wins.
DETECT = (("csm", ("csm",)), ("orpheus", ("orpheus",)), ("oute", ("outetts", "oute-tts")),
          ("spark", ("spark-tts",)), ("llasa", ("llasa",)))


def detect_family(model_name: str, model_type: str = "") -> Optional[str]:
    hay = f"{model_type} {model_name}".lower()
    return next((fam for fam, keys in DETECT if any(k in hay for k in keys)), None)


def pick_format(config: Mapping, model_type: str = "", required: bool = True):
    """The format for this run: ``tts_format:`` wins, else the name / model_type.

    Returns None when nothing matched and ``required`` is False (the caller
    can retry with the model's ``model_type``).
    """
    family = str(config.get("tts_format") or "").strip().lower() or \
        detect_family(str(config.get("model_name", "")), model_type)
    if not family:
        if not required:
            return None
        raise ValueError(f"Cannot tell the TTS family of '{config.get('model_name')}'. "
                         f"Set tts_format: one of {', '.join(FORMATS)}.")
    entry = FORMATS.get(family)
    if entry is None:
        raise ValueError(f"tts_format '{family}' is unknown. Choose one of: {', '.join(FORMATS)}.")
    if isinstance(entry, Unsupported):
        raise NotImplementedError(f"tts_format '{family}' is not supported yet: it needs {entry.needs}.")
    try:
        return entry(**(config.get("tts_tokens") or {}))
    except TypeError as exc:
        raise ValueError(f"tts_tokens does not fit tts_format '{family}': {exc}") from exc


# -- batching ---------------------------------------------------------------
PAD_VALUES = {"labels": IGNORE, "attention_mask": 0, "input_values_cutoffs": -1}


def collate(features: Sequence[Mapping], pad_id: int = 0) -> Dict[str, Any]:
    """Right-pad every key of the batch to its longest shape and stack."""
    import torch
    import torch.nn.functional as F
    batch = {}
    for key in features[0]:
        vals = [torch.as_tensor(f[key]) for f in features]
        shape = [max(v.shape[d] for v in vals) for d in range(vals[0].dim())]
        fill = PAD_VALUES.get(key, pad_id if key == "input_ids" else 0)
        padded = []
        for v in vals:
            pad = []
            for d in reversed(range(v.dim())):
                pad += [0, shape[d] - v.shape[d]]
            padded.append(F.pad(v, pad, value=fill) if any(pad) else v)
        batch[key] = torch.stack(padded)
    return batch


# -- audio ------------------------------------------------------------------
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
            raise RuntimeError(f"soundfile is needed to read audio files: {INSTALL_HINT}") from exc
        if isinstance(value, Mapping) and value.get("bytes"):
            src = io.BytesIO(value["bytes"])
        else:
            src = value.get("path") if isinstance(value, Mapping) else value
            if audio_dir and not os.path.isabs(str(src)):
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
