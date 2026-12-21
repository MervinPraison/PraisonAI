"""Deterministic unit tests for praisonai.computer.audio."""

from __future__ import annotations

import array
import math
import pytest

from praisonai.computer.audio import (
    AudioInputConfig,
    EarlyTranscriber,
    EchoGate,
    NoiseEscapeVAD,
    PCM16Resampler,
    SmartTurnEndpointDetector,
    resample_pcm16,
)


def _pcm_const(value: int, num_samples: int) -> bytes:
    return array.array("h", [value] * num_samples).tobytes()


def _pcm_sine(amplitude: int, freq_hz: float, sample_rate: int, num_samples: int) -> bytes:
    arr = array.array(
        "h",
        [
            int(round(amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)))
            for i in range(num_samples)
        ],
    )
    return arr.tobytes()


def _unpack_i16(data: bytes) -> list[int]:
    arr = array.array("h")
    arr.frombytes(data)
    return list(arr)


class TestResampler:
    def test_48k_to_16k_exact_length_and_area_average(self) -> None:
        # 20 ms at 48 kHz = 960 samples -> exactly 320 samples at 16 kHz
        samples = [300, 600, 900] * 320
        raw = array.array("h", samples).tobytes()
        out = resample_pcm16(raw, 48000, 16000)
        unpacked = _unpack_i16(out)
        assert len(unpacked) == 320
        assert all(v == 600 for v in unpacked)

    def test_48k_to_24k_exact_length_and_values(self) -> None:
        samples = [1000, 3000] * 480
        raw = array.array("h", samples).tobytes()
        out = resample_pcm16(raw, 48000, 24000)
        unpacked = _unpack_i16(out)
        assert len(unpacked) == 480
        assert all(v == 2000 for v in unpacked)

    def test_44100_to_16000_zero_fractional_drift_across_callbacks(self) -> None:
        # 1 full second at 44100 Hz fed in awkward 1024-sample callbacks must produce
        # strictly 16000 samples at 16 kHz with zero drift!
        resampler = PCM16Resampler(44100, 16000)
        full = _pcm_const(1234, 44100)
        out_chunks = []
        step_bytes = 1024 * 2
        for pos in range(0, len(full), step_bytes):
            out_chunks.append(resampler.process(full[pos : pos + step_bytes]))
        combined = _unpack_i16(b"".join(out_chunks))
        assert len(combined) == 16000
        assert all(v == 1234 for v in combined)

    def test_invalid_pcm_alignment_raises(self) -> None:
        with pytest.raises(ValueError, match="not a multiple"):
            resample_pcm16(b"\x00\x01\x02", 48000, 16000)

    def test_audio_input_config_defaults_and_a2dp_preservation(self) -> None:
        cfg = AudioInputConfig()
        assert cfg.channel_map == (0,)
        assert cfg.disable_voice_processing_when_no_tts is True
        assert cfg.voice_processing_enabled(tts_active=False) is False
        assert cfg.voice_processing_enabled(tts_active=True) is True


class TestEchoGate:
    def test_passes_when_no_playback_or_below_silence_power(self) -> None:
        now = [10.0]
        gate = EchoGate(clock=lambda: now[0])
        quiet_tts = _pcm_const(10, 480)  # power = 100 < silence_power 4096
        gate.record_playback(quiet_tts, sample_rate=24000)
        mic = _pcm_const(50, 320)
        dec = gate.evaluate(mic)
        assert dec.allow is True
        assert dec.suppressed is False

    def test_suppresses_during_playback_and_150ms_tail_then_passes(self) -> None:
        now = [100.0]
        gate = EchoGate(echo_tail_s=0.15, silence_power=4096.0, clock=lambda: now[0])
        # 200 ms of loud TTS at amplitude 1000 -> power 1_000_000
        loud_tts = _pcm_const(1000, 4800)
        gate.record_playback(loud_tts, sample_rate=24000, started_at=100.0, duration_s=0.20)

        echo_mic = _pcm_const(800, 320)  # power 640_000 <= 1_000_000 * 2.25
        # Inside playback window
        now[0] = 100.10
        assert gate.should_pass(echo_mic) is False

        # Inside 150ms reverberation tail (end=100.20, tail ends 100.35)
        now[0] = 100.30
        assert gate.should_pass(echo_mic) is False

        # Past tail
        now[0] = 100.36
        assert gate.should_pass(echo_mic) is True

    def test_barge_in_ratio_and_400ms_voice_hold(self) -> None:
        now = [50.0]
        gate = EchoGate(
            echo_tail_s=0.15,
            silence_power=4096.0,
            barge_in_ratio=2.25,
            voice_hold_s=0.40,
            clock=lambda: now[0],
        )
        # Speaker RMS = 1000 -> power = 1_000_000; barge-in threshold = 2_250_000 (RMS > 1500)
        gate.record_playback(
            _pcm_const(1000, 24000),
            sample_rate=24000,
            started_at=50.0,
            duration_s=1.0,
        )

        # User speaks loudly (RMS = 1600 -> power 2_560_000 > 2_250_000) -> barge-in!
        now[0] = 50.10
        dec = gate.evaluate(_pcm_const(1600, 320))
        assert dec.allow is True
        assert dec.barge_in is True
        assert gate.barge_in_count == 1

        # Softer syllable 250 ms later is still allowed by 400 ms voice hold!
        now[0] = 50.35
        dec2 = gate.evaluate(_pcm_const(500, 320))
        assert dec2.allow is True
        assert dec2.barge_in is False

        # After 400 ms voice hold expires (50.10 + 0.40 = 50.50), soft echo is suppressed again
        now[0] = 50.55
        dec3 = gate.evaluate(_pcm_const(500, 320))
        assert dec3.allow is False
        assert dec3.suppressed is True


class TestNoiseEscapeVADAndHelpers:
    def test_zero_dollar_idle_gating_on_silence(self) -> None:
        vad = NoiseEscapeVAD(sample_rate=16000)
        silence = _pcm_const(0, 320)  # 20 ms
        events = [vad.process_chunk(silence) for _ in range(25)]
        assert all(ev.state == "idle" and ev.should_transmit is False for ev in events)

    def test_speech_start_pre_roll_and_hangover_completion(self) -> None:
        vad = NoiseEscapeVAD(
            start_ms=60,
            hangover_ms=100,
            pre_roll_chunks=3,
            sample_rate=16000,
        )
        quiet = _pcm_const(5, 320)  # 20 ms
        for _ in range(5):
            assert vad.process_chunk(quiet).should_transmit is False

        # Dynamic human speech (varying amplitude between syllables -> does not trigger noise escape)
        started = False
        for i in range(10):
            amp = 8000 if i % 2 == 0 else 1500
            ev = vad.process_chunk(_pcm_sine(amp, 300.0, 16000, 320))
            if ev.state == "speech_start":
                started = True
                # Includes 3 pre-roll chunks + 3 onset chunks = 6 * 640 bytes
                assert len(ev.audio_bytes) >= 6 * 640
        assert started is True

        # Trailing silence >= hangover_ms ends utterance cleanly
        ended = None
        for _ in range(10):
            ev = vad.process_chunk(quiet)
            if ev.state == "speech_end":
                ended = ev
                break
        assert ended is not None
        assert ended.should_transmit is True
        assert len(ended.audio_bytes) > 0

    def test_continuous_fan_noise_triggers_noise_escape(self) -> None:
        vad = NoiseEscapeVAD(
            margin_db=12.0,
            min_db=-45.0,
            start_ms=60,
            noise_escape_ms=750,
            noise_escape_db=10.0,
            noise_steady_db=6.0,
            sample_rate=16000,
        )
        # Establish quiet room floor around -70 dBFS
        quiet = _pcm_const(10, 320)
        for _ in range(10):
            vad.process_chunk(quiet)
        old_floor = vad.noise_floor_db

        # Sudden steady fan noise (~ -20 dBFS, constant envelope) for 1 second (50 chunks * 20 ms)
        fan = _pcm_const(3200, 320)
        states = [vad.process_chunk(fan).state for _ in range(50)]
        assert "noise_escape" in states
        assert vad.noise_escape_count >= 1
        assert vad.noise_floor_db > old_floor + 10.0
        # Subsequent fan chunks are now gated idle ($0)
        assert vad.process_chunk(fan).should_transmit is False

    def test_smart_turn_heuristic_distinguishes_conjunction_vs_complete(self) -> None:
        det = SmartTurnEndpointDetector(model_path=None)
        inc = det.predict(b"\x00\x00" * 160, trailing_silence_ms=300, transcript="Open Safari and")
        comp = det.predict(b"\x00\x00" * 160, trailing_silence_ms=450, transcript="Open Safari.")
        assert inc.used_onnx is False
        assert inc.is_complete is False
        assert comp.is_complete is True
        assert comp.probability > inc.probability

    def test_early_transcriber_local_only_and_strict_quiet_pause(self) -> None:
        with pytest.raises(ValueError, match="local STT only"):
            EarlyTranscriber(transcribe_fn=lambda b, sr: "x", is_local=False)

        calls = []
        et = EarlyTranscriber(
            transcribe_fn=lambda b, sr: (calls.append(len(b)), "hello world")[1],
            pause_ms=250,
            quiet_margin_db=3.0,
            sample_rate=16000,
        )
        loud = _pcm_const(8000, 320)  # 20 ms
        quiet = _pcm_const(1, 320)  # 20 ms
        assert et.feed(loud, threshold_db=-35.0) is None
        # 12 quiet chunks = 240 ms < 250 ms
        for _ in range(12):
            assert et.feed(quiet, threshold_db=-35.0) is None
        # 13th quiet chunk crosses 250 ms -> triggers local speculative run once
        res = et.feed(quiet, threshold_db=-35.0)
        assert res == "hello world"
        assert et.speculative_runs == 1
        assert len(calls) == 1
        # Further quiet chunks in the same pause do not double-run
        assert et.feed(quiet, threshold_db=-35.0) is None
        assert et.speculative_runs == 1
