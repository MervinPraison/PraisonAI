"""Codec wrappers for the token-text TTS families (see ``formats.py``).

Each follows the ``AudioCodec`` protocol (``sample_rate``, ``vocab_size``,
``frame_size``, ``encode``, ``decode``). Their packages are not on the
``[tts]`` extra because they pin old torch versions or are not on PyPI; a
missing one raises with the exact install line (the same as Unsloth's
notebooks). Config keys: ``codec_device`` (default: the GPU when there is one, else cpu), ``xcodec2_model``,
``spark_model`` (default: the Spark checkpoint the LM came from),
``dac_model``, ``oute_aligner_model``.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Mapping, Sequence

from praisonai_train.train._audio import codec_device

logger = logging.getLogger(__name__)

XCODEC2_HINT = ("pip install --no-deps xcodec2==0.1.5 vector_quantize_pytorch==1.17.8 "
                "torchtune 'torchao<0.18.0' einx torch_einops_utils")
SPARK_HINT = ("git clone https://github.com/SparkAudio/Spark-TTS and put it on PYTHONPATH "
              "(pip install omegaconf einx soundfile)")
DAC_HINT = ("pip install --no-deps descript-audio-codec descript-audiotools julius && "
            "pip install argbind pyloudnorm flatten_dict ffmpy randomname "
            "importlib_resources tensorboard einops torchaudio")


def _need(module: str, hint: str, family: str):
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise RuntimeError(f"{family} needs the '{module}' package: {hint}") from exc


def _device(cfg: Mapping) -> str:
    return codec_device(cfg)


class XCodec2Codec:
    """Llasa's codec: one 65536-entry codebook at 50 ids a second, 16 kHz."""
    sample_rate, vocab_size, frame_size = 16000, 65536, 1

    def __init__(self, cfg: Mapping):
        mod = _need("xcodec2.modeling_xcodec2", XCODEC2_HINT, "Llasa")
        name, self.device = cfg.get("xcodec2_model") or "HKUST-Audio/xcodec2", _device(cfg)
        self.model = mod.XCodec2Model.from_pretrained(name)
        try:  # the published weights name the snake activations' bias "beta" (Unsloth's fix)
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            sd = load_file(hf_hub_download(name, "model.safetensors"))
            self.model.load_state_dict({k[:-4] + "bias": v for k, v in sd.items()
                                        if k.endswith(".act.beta")}, strict=False)
        except Exception as exc:  # noqa: BLE001 - a local or already-fixed checkpoint
            logger.info("xcodec2: activation bias fix not applied: %s", exc)
        self.model = self.model.eval().to(self.device)

    def encode(self, waveform) -> List[int]:
        import torch
        x = torch.as_tensor(waveform, dtype=torch.float32).reshape(1, -1).to(self.device)
        with torch.inference_mode():
            return self.model.encode_code(x)[0][0].reshape(-1).tolist()

    def decode(self, ids: Sequence[int]):
        import torch
        if not ids:
            return torch.zeros(0).numpy()
        codes = torch.tensor(list(ids), device=self.device).reshape(1, 1, -1)
        with torch.inference_mode():
            return self.model.decode_code(codes)[0, 0].float().cpu().numpy()


def spark_root(model_name: str) -> str:
    """The Spark checkpoint folder (holding BiCodec/ and wav2vec2-...) for an LM path or hub id."""
    path = os.path.normpath(model_name)
    if os.path.basename(path) == "LLM":
        return os.path.dirname(path)
    if os.path.isdir(path):
        return path
    from huggingface_hub import snapshot_download
    return snapshot_download(model_name)


class BiCodecCodec:
    """Spark-TTS's BiCodec: ``global_count`` speaker ids, then semantic ids
    (8192 entries, 50 a second), 16 kHz. ``encode`` returns globals + semantics."""
    frame_size, vocab_size = 1, 8192

    def __init__(self, cfg: Mapping):
        mod = _need("sparktts.models.audio_tokenizer", SPARK_HINT, "Spark-TTS")
        self.device = _device(cfg)
        root = cfg.get("spark_model") or spark_root(str(cfg["model_name"]))
        self.tok = mod.BiCodecTokenizer(root, self.device)
        self.sample_rate = int(self.tok.config["sample_rate"])
        self.global_count = int(cfg.get("spark_global_tokens") or 32)

    def encode(self, waveform) -> List[int]:
        import numpy as np
        import torch
        wav = np.asarray(waveform, dtype=np.float32)
        if self.tok.config.get("volume_normalize"):
            from sparktts.utils.audio import audio_volume_normalize
            wav = audio_volume_normalize(wav)
        ref = torch.from_numpy(self.tok.get_ref_clip(wav)).unsqueeze(0).float().to(self.device)
        with torch.inference_mode():
            feat = self.tok.extract_wav2vec2_features(wav)
            sem, glob = self.tok.model.tokenize({
                "wav": torch.from_numpy(wav).unsqueeze(0).float().to(self.device),
                "ref_wav": ref, "feat": feat.to(self.device)})
        glob = glob.reshape(-1).tolist()
        self.global_count = len(glob)
        return glob + sem.reshape(-1).tolist()

    def decode(self, ids: Sequence[int]):
        import torch
        n = self.global_count
        if len(ids) <= n:
            return torch.zeros(0).numpy()
        glob = torch.tensor([list(ids[:n])], device=self.device)
        sem = torch.tensor([list(ids[n:])], device=self.device)
        with torch.inference_mode():
            return self.tok.detokenize(glob, sem).reshape(-1)


# -- OuteTTS ----------------------------------------------------------------
def _pitch(x, sr: int, lo: float = 75.0, hi: float = 600.0, fl: int = 400, hop: int = 160,
           threshold: float = 0.3) -> float:
    """OuteTTS's mean autocorrelation pitch, scaled to 0-1 (numpy port)."""
    import numpy as np
    x = np.pad(x, (0, (fl - len(x) % hop) % hop))
    if len(x) < fl:
        return 0.0
    frames = np.lib.stride_tricks.sliding_window_view(x, fl)[::hop]
    frames = frames * (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(fl) / fl))  # periodic Hann
    ac = np.fft.irfft(np.abs(np.fft.rfft(frames, n=2 * fl, axis=1)) ** 2, axis=1)[:, :fl]
    a, b = max(1, int(sr / hi)), min(fl, int(sr / lo))
    peak = ac[:, a:b].argmax(axis=1) + a
    value = ac[np.arange(len(ac)), peak]
    i = np.clip(peak, 1, fl - 2)
    r = np.arange(len(ac))
    p, q, s = ac[r, i - 1], ac[r, i], ac[r, i + 1]
    delta = np.where((peak > 0) & (peak < fl - 1), 0.5 * (p - s) / (p - 2 * q + s + 1e-8), 0.0)
    period = (peak + delta) / sr
    pitch = np.where(period > 0, 1.0 / np.where(period > 0, period, 1), 0.0)
    pitch = np.clip(np.where(value / (ac[:, 0] + 1e-8) > threshold, pitch, 0.0), lo, hi)
    return float(np.clip((pitch.mean() - lo) / (hi - lo), 0.0, 1.0))


def oute_features(wav, sr: int) -> Dict[str, int]:
    """Energy, spectral centroid and pitch of a clip, each scaled to 0-100 (OuteTTS v3)."""
    import numpy as np
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if x.size == 0 or not np.isfinite(x).all():
        return {"energy": 0, "spectral_centroid": 0, "pitch": 0}
    spec = np.abs(np.fft.rfft(x))
    centroid = (np.linspace(0, sr / 2, spec.size) * spec).sum() / (spec.sum() + 1e-10)
    vals = {"energy": float(np.sqrt((x ** 2).mean())), "spectral_centroid": centroid / (sr / 2),
            "pitch": _pitch(x, sr)}
    return {k: round(v * 100) for k, v in vals.items()}


class OuteDacCodec:
    """OuteTTS 1.0's DAC (ibm-research/DAC.speech.v1.0, 24 kHz, 2 codebooks of
    1024, 75 frames a second); ids are ``c1, c2`` pairs. Also aligns words
    (a Whisper model through the transformers ASR pipeline) and measures the
    prompt's audio features."""
    sample_rate, vocab_size, frame_size = 24000, 1024, 2

    def __init__(self, cfg: Mapping):
        dac = _need("dac", DAC_HINT, "OuteTTS")
        from huggingface_hub import hf_hub_download
        self.device = _device(cfg)
        path = cfg.get("dac_model") or hf_hub_download(
            "ibm-research/DAC.speech.v1.0", "weights_24khz_1.5kbps_v1.0.pth")
        self.model = dac.DAC.load(path).to(self.device).eval()
        self.aligner_name = cfg.get("oute_aligner_model") or "openai/whisper-large-v3-turbo"
        self._aligner = None

    def _loudness(self, wav):
        """-18 LUFS, peak at most -1 dBFS, as OuteTTS does before encoding."""
        import numpy as np
        try:
            import pyloudnorm as pyln
        except ImportError:
            return wav
        meter = pyln.Meter(self.sample_rate, block_size=0.4)
        padded = np.pad(wav, (0, max(0, int(0.4 * self.sample_rate) - len(wav))))
        out = pyln.normalize.loudness(padded, meter.integrated_loudness(padded), -18.0)
        if np.abs(out).max() > 10 ** (-1 / 20):
            out = pyln.normalize.peak(out, -1.0)
        return out[: len(wav)].astype(np.float32)

    def encode(self, waveform) -> List[int]:
        import numpy as np
        import torch
        x = torch.from_numpy(self._loudness(np.asarray(waveform, dtype=np.float32)))
        hop = self.model.hop_length
        x = torch.nn.functional.pad(x, (0, -len(x) % hop)).reshape(1, 1, -1).to(self.device)
        with torch.inference_mode():
            codes = self.model.encode(x, None)[1][0, :2]
        return [int(c) for pair in zip(*codes.tolist()) for c in pair]

    def decode(self, ids: Sequence[int]):
        import torch
        n = len(ids) // 2
        if not n:
            return torch.zeros(0).numpy()
        codes = torch.tensor([[list(ids[0:2 * n:2]), list(ids[1:2 * n:2])]], device=self.device)
        with torch.inference_mode():
            z = self.model.quantizer.from_codes(codes)[0]
            return self.model.decode(z).reshape(-1).float().cpu().numpy()

    def features(self, wav) -> Dict[str, int]:
        return oute_features(wav, self.sample_rate)

    def align(self, waveform, text: str) -> List[dict]:
        """Word timings ``[{word, start, end}]`` (seconds) from the aligner."""
        if self._aligner is None:
            from transformers import pipeline
            self._aligner = pipeline("automatic-speech-recognition", model=self.aligner_name,
                                     device=self.device)
        from praisonai_train.train.tts.formats import load_waveform
        wav = load_waveform({"array": waveform, "sampling_rate": self.sample_rate}, 16000)
        out = self._aligner({"raw": wav, "sampling_rate": 16000}, return_timestamps="word")
        return [{"word": c["text"].strip(), "start": float(c["timestamp"][0]),
                 "end": float(c["timestamp"][1] if c["timestamp"][1] is not None else c["timestamp"][0])}
                for c in out.get("chunks", []) if c["text"].strip()]
