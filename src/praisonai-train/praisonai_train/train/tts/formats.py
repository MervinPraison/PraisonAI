"""Audio codecs and per-family training formats for ``task: tts``.

Two small protocols keep model families apart:

* :class:`AudioCodec` turns a waveform into codec token ids and back
  (``sample_rate``, ``vocab_size``, ``frame_size``, ``encode``, ``decode``).
* :class:`TTSFormat` says how text, an optional speaker and the audio become
  one training example (input ids + labels), and how the model speaks a text
  for the round-trip eval.

``FORMATS`` maps a family to its format; ``pick_format`` chooses it from
``tts_format:`` or the model's name / ``model_type``. ``CODECS`` maps a codec
name to a factory; the codec wrappers for OuteTTS (DAC), Spark-TTS (BiCodec)
and Llasa (XCodec2) live in ``codecs.py`` and say how to install their package
when it is missing.

OuteTTS, Spark-TTS and Llasa write audio as named tokens in the LM's own
vocabulary (``<|c1_5|>``, ``<|bicodec_semantic_5|>``, ``<|s_5|>``), so they
share :class:`TokenTextFormat`: a prompt string, an audio string, and a regex
that reads codec ids back out of generated text. Layouts follow Unsloth's TTS
notebooks.

Heavy imports happen inside functions: importing this module needs nothing.
"""
from __future__ import annotations

import io
import logging
import os
import re
import unicodedata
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


def _codec(cls_name: str):
    def make(cfg):
        from praisonai_train.train.tts import codecs
        return getattr(codecs, cls_name)(cfg)
    return make


CODECS = {"snac": lambda cfg: SNACCodec(cfg.get("snac_model") or "hubertsiuzdak/snac_24khz",
                                         cfg.get("codec_device") or "cpu"),
          "xcodec2": _codec("XCodec2Codec"), "bicodec": _codec("BiCodecCodec"),
          "dac": _codec("OuteDacCodec")}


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


class TokenTextFormat:
    """Base for families whose codec ids are named tokens of the LM.

    A subclass gives ``prompt`` (text up to where the model starts speaking),
    ``audio`` (codec ids rendered as tokens, ending with ``stop``) and
    ``codes`` (codec ids read back from generated text). Only the audio part
    is trained unless ``train_on_text``.
    """
    native = False
    stop = ""

    def prompt(self, ctx, text: str, speaker) -> str:
        raise NotImplementedError

    def audio(self, ctx, text: str, waveform) -> str:
        raise NotImplementedError

    def codes(self, ctx, generated: str) -> List[int]:
        raise NotImplementedError

    def build(self, ctx, text, speaker, waveform):
        enc = ctx.tokenizer.encode
        prompt = enc(self.prompt(ctx, text, speaker), add_special_tokens=False)
        audio = enc(self.audio(ctx, text, waveform), add_special_tokens=False)
        ids = prompt + audio
        labels = list(ids) if ctx.train_on_text else [IGNORE] * len(prompt) + audio
        return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}

    def synthesize(self, ctx, model, text, speaker, **generate_kwargs):
        import torch
        tok = ctx.tokenizer
        ids = torch.tensor([tok.encode(self.prompt(ctx, text, speaker), add_special_tokens=False)],
                           device=model.device)
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             eos_token_id=tok.convert_tokens_to_ids(self.stop), **generate_kwargs)
        said = tok.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=False)
        return ctx.codec.decode(self.codes(ctx, said))


def _ids(pattern: str, text: str) -> List[int]:
    return [int(x) for x in re.findall(pattern, text)]


def _with_speaker(text: str, speaker) -> str:
    return text if speaker in (None, "") else f"{speaker}: {text}"


class LlasaFormat(TokenTextFormat):
    """Llasa: a Llama chat turn, XCodec2 ids (one codebook, 16 kHz) as
    ``<|s_N|>``. User: ``Convert the text to speech:<|TEXT_UNDERSTANDING_START|>
    text<|TEXT_UNDERSTANDING_END|>``; assistant: ``<|SPEECH_GENERATION_START|>``
    then the speech tokens and ``<|SPEECH_GENERATION_END|>``."""
    family = "llasa"
    codec = "xcodec2"
    lora_targets = ("q_proj", "v_proj")
    stop = "<|SPEECH_GENERATION_END|>"

    def prompt(self, ctx, text, speaker):
        chat = [{"role": "user", "content": "Convert the text to speech:<|TEXT_UNDERSTANDING_START|>"
                 f"{_with_speaker(text, speaker)}<|TEXT_UNDERSTANDING_END|>"},
                {"role": "assistant", "content": "<|SPEECH_GENERATION_START|>"}]
        return ctx.tokenizer.apply_chat_template(chat, tokenize=False, continue_final_message=True)

    def audio(self, ctx, text, waveform):
        return "".join(f"<|s_{c}|>" for c in ctx.codec.encode(waveform)) + self.stop

    def codes(self, ctx, generated):
        return _ids(r"<\|s_(\d+)\|>", generated)


class SparkFormat(TokenTextFormat):
    """Spark-TTS: a Qwen LM (the ``LLM`` folder of the checkpoint) over BiCodec
    ids, a fixed run of global (speaker) tokens then semantic tokens:
    ``<|task_tts|><|start_content|>text<|end_content|><|start_global_token|>``
    globals ``<|end_global_token|><|start_semantic_token|>`` semantics
    ``<|end_semantic_token|><|im_end|>``. The codec's ids are the globals
    followed by the semantics (``codec.global_count`` of the first kind)."""
    family = "spark"
    codec = "bicodec"
    lora_targets = LLAMA_TARGETS
    stop = "<|im_end|>"
    subfolder = "LLM"

    def prompt(self, ctx, text, speaker):
        return f"<|task_tts|><|start_content|>{_with_speaker(text, speaker)}<|end_content|><|start_global_token|>"

    def audio(self, ctx, text, waveform):
        ids, n = ctx.codec.encode(waveform), ctx.codec.global_count
        return ("".join(f"<|bicodec_global_{c}|>" for c in ids[:n])
                + "<|end_global_token|><|start_semantic_token|>"
                + "".join(f"<|bicodec_semantic_{c}|>" for c in ids[n:])
                + "<|end_semantic_token|>" + self.stop)

    def codes(self, ctx, generated):
        glob = _ids(r"<\|bicodec_global_(\d+)\|>", generated)
        sem = _ids(r"<\|bicodec_semantic_(\d+)\|>", generated)
        # the speaker encoder needs exactly global_count ids; an early stop is unusable
        return glob + sem if len(glob) == ctx.codec.global_count and sem else []

    def model_path(self, name: str) -> str:
        """The LM inside a Spark checkpoint (``<repo>/LLM``), downloading a hub id."""
        if os.path.basename(os.path.normpath(name)) == self.subfolder:
            return name
        if not os.path.isdir(name):
            from huggingface_hub import snapshot_download
            name = snapshot_download(name)
        return os.path.join(name, self.subfolder)


def oute_normalize(text: str) -> str:
    """The text clean-up OuteTTS applies before its prompt (quotes, dashes,
    spacing around punctuation)."""
    text = unicodedata.normalize("NFKC", str(text)).replace("\u2026", "...")
    for pat, rep in ((r"\.{2,}", "..."), (r"[\u201c\u201d\u201e\u201f\u00ab\u00bb]", '"'),
                     (r"[\u2018\u2019\u201b\u2039\u203a`\u00b4]", "'"),
                     (r"[\u2013\u2014\u2015\u2212\u2010]", "-"), (r"-{2,}", "-"),
                     (r"[\x00-\x1F\x7F-\x9F\u00AD\u200B-\u200D\uFEFF]", ""), (r"\s+", " "),
                     (r"\s+([,.?!:;])", r"\1"), (r"([,.?!:;])(?=[^\s,.?!:;])", r"\1 "),
                     (r"([?!])\1+", r"\1"), (r"\s+", " ")):
        text = re.sub(pat, rep, text)
    return text.replace('"', "").strip()


class OuteFormat(TokenTextFormat):
    """OuteTTS 1.0 (v3 prompt): DAC ids (two codebooks, 75 frames a second,
    24 kHz) grouped by word, each word with its duration and energy /
    spectral-centroid / pitch tokens, after the clip's global features.
    Word timings come from the codec's aligner (Whisper, as the notebook).
    The speaker is not part of the prompt (OuteTTS clones from a reference)."""
    family = "oute"
    codec = "dac"
    lora_targets = ("q_proj", "v_proj")
    stop = "<|audio_end|>"
    frames_per_second = 75
    max_extension = 20   # frames added before the first and after the last word

    def prompt(self, ctx, text, speaker):
        return f"<|im_start|>\n<|text_start|>{oute_normalize(text)}<|text_end|>\n<|audio_start|>\n"

    @staticmethod
    def features(f: Mapping) -> str:
        return "".join(f"<|{k}_{f.get(k, 0)}|>" for k in ("energy", "spectral_centroid", "pitch"))

    def word_spans(self, words: Sequence[Mapping], n_frames: int) -> List[tuple]:
        """(start, end) frame of each word: back to back, the first and last
        widened by ``max_extension`` frames."""
        tps, spans, start = self.frames_per_second, [], None
        for i, w in enumerate(words):
            if start is None:
                start = max(0, int(w["start"] * tps) - self.max_extension)
            end = min(n_frames, int(w["end"] * tps) + self.max_extension) \
                if i == len(words) - 1 else int(w["end"] * tps)
            spans.append((start, end))
            start = end
        return spans

    def audio(self, ctx, text, waveform):
        codec, sr = ctx.codec, ctx.sample_rate
        ids = codec.encode(waveform)
        c1, c2 = ids[0::2], ids[1::2]
        words = codec.align(waveform, text)
        out = []
        for w, (a, b) in zip(words, self.word_spans(words, len(c1))):
            seg = waveform[int(w["start"] * sr):int(w["end"] * sr)]
            pairs = "".join(f"<|c1_{x}|><|c2_{y}|>" for x, y in zip(c1[a:b], c2[a:b]))
            out.append(f"<|word_start|>{w['word'].strip()}<|features|>"
                       f"<|t_{len(c1[a:b]) / self.frames_per_second:.2f}|>"
                       f"{self.features(codec.features(seg))}<|code|>{pairs}<|word_end|>")
        return (f"<|global_features_start|>{self.features(codec.features(waveform))}"
                f"<|global_features_end|>\n" + "\n".join(out) + f"\n{self.stop}\n<|im_end|>\n")

    def codes(self, ctx, generated):
        c1, c2 = _ids(r"<\|c1_(\d+)\|>", generated), _ids(r"<\|c2_(\d+)\|>", generated)
        return [x for pair in zip(c1, c2) for x in pair]


FORMATS: Dict[str, Any] = {
    "orpheus": OrpheusFormat,
    "csm": CsmFormat,
    "oute": OuteFormat,
    "spark": SparkFormat,
    "llasa": LlasaFormat,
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
