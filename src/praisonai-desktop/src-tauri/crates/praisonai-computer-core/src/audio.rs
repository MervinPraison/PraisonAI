//! Pure-Rust full-duplex audio pipeline (`cpal 0.18` + `aec3 0.5`).
//!
//! Architectural guarantees:
//! - **Zero C++ `webrtc-audio-processing`** dependency (pure-Rust `aec3 0.5`).
//! - **Zero macOS `VoiceProcessingIO`** audio unit usage — standard CoreAudio/WASAPI/ALSA
//!   streams via `cpal 0.18` preserve Bluetooth AirPods A2DP stereo playback.
//! - Exact 3:2 rational polyphase FIR downsampler (`Resampler24kTo16k`) converts 24 kHz TTS
//!   playback reference frames (240 samples / 10 ms) to 16 kHz (160 samples / 10 ms) for
//!   `aec3`'s render reference while keeping actual speaker output at native 24 kHz.
//! - Honors `PRAISONAI_AEC_ENABLED` (`RuntimeFeatureFlags::aec_enabled`) so operators can
//!   bypass `aec3` at runtime without rebuilding.

use std::collections::VecDeque;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use aec3::api::{EchoCanceller3Config, EchoControl};
use aec3::audio_processing::aec3::echo_canceller3::EchoCanceller3;
use aec3::audio_processing::audio_buffer::AudioBuffer;
use aec3::audio_processing::audio_util::float_s16_to_s16;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::Sample;
use serde::{Deserialize, Serialize};

use crate::driver::RuntimeFeatureFlags;
use crate::ipc::{FrameError, MediaFrame, MediaFrameKind};

/// Standard microphone capture sample rate (`PCM16_16k_in`, wire frame `0x02`).
pub const AUDIO_IN_SAMPLE_RATE_HZ: u32 = 16_000;

/// Standard speaker playback sample rate (`PCM16_24k_out`, wire frame `0x03`).
pub const AUDIO_OUT_SAMPLE_RATE_HZ: u32 = 24_000;

/// Frame duration processed by `aec3` (10 ms).
pub const AUDIO_FRAME_DURATION_MS: usize = 10;

/// Mono sample count per 10 ms frame at 16 kHz (`16_000 / 100`).
pub const SAMPLES_PER_10MS_16K: usize = 160;

/// Mono sample count per 10 ms frame at 24 kHz (`24_000 / 100`).
pub const SAMPLES_PER_10MS_24K: usize = 240;

/// Default WASAPI/CoreAudio callback stall threshold (3 seconds).
pub const DEFAULT_WATCHDOG_STALL_THRESHOLD_MS: u64 = 3_000;

/// Default macOS discrete-microphone channel selector (`[0]` avoids mixing dead channels).
pub const MACOS_DISCRETE_MIC_CHANNEL_MAP: [usize; 1] = [0];

/// Default maximum buffered 24 kHz playback frames (~20.5 s at 20 ms/frame, ~10.24 s at 10 ms/frame).
pub const DEFAULT_MAX_PLAYBACK_QUEUE_FRAMES: usize = 1024;

/// Configuration for the pure-Rust `cpal` + `aec3` duplex audio pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioPipelineConfig {
    pub input_sample_rate_hz: u32,
    pub output_sample_rate_hz: u32,
    pub aec_enabled: bool,
}

impl Default for AudioPipelineConfig {
    fn default() -> Self {
        Self::from_flags(RuntimeFeatureFlags::from_env())
    }
}

impl AudioPipelineConfig {
    /// Construct an audio pipeline config honoring [`RuntimeFeatureFlags::aec_enabled`].
    pub const fn from_flags(flags: RuntimeFeatureFlags) -> Self {
        Self {
            input_sample_rate_hz: AUDIO_IN_SAMPLE_RATE_HZ,
            output_sample_rate_hz: AUDIO_OUT_SAMPLE_RATE_HZ,
            aec_enabled: flags.aec_enabled,
        }
    }
}

/// Snapshot of `aec3` telemetry metrics exposed to diagnostics and soak tests.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct AecMetrics {
    pub echo_return_loss_db: f64,
    pub echo_return_loss_enhancement_db: f64,
    pub delay_ms: i32,
}

/// Number of FIR taps per polyphase branch in [`Resampler24kTo16k`].
///
/// The prototype 48 kHz low-pass FIR has `2 * TAPS_PER_PHASE = 32` symmetric taps,
/// yielding an exact 2:3 rational polyphase filter with ~0.32 ms group delay and > 50 dB
/// stopband attenuation above the 8 kHz Nyquist of 16 kHz.
const RESAMPLER_TAPS_PER_PHASE: usize = 16;

/// Exact 3:2 rational polyphase windowed-sinc FIR downsampler (`24 kHz → 16 kHz`).
///
/// Converts 24 kHz TTS playback reference audio (`240 samples / 10 ms`) into 16 kHz
/// mono reference audio (`160 samples / 10 ms`) for `aec3` without altering the native
/// 24 kHz playback stream sent to the speaker.
#[derive(Debug, Clone)]
pub struct Resampler24kTo16k {
    /// Even-phase FIR taps (`h[2j]`, normalized to unit DC gain).
    phase0: [f64; RESAMPLER_TAPS_PER_PHASE],
    /// Odd-phase FIR taps (`h[2j + 1]`, normalized to unit DC gain).
    phase1: [f64; RESAMPLER_TAPS_PER_PHASE],
    /// Sliding 24 kHz input delay line (`history[0]` is newest sample).
    history: [f64; RESAMPLER_TAPS_PER_PHASE],
    /// Pending input samples for non-multiple-of-3 streaming chunks (`0..3`).
    pending: [f64; 3],
    pending_len: usize,
}

impl Default for Resampler24kTo16k {
    fn default() -> Self {
        Self::new()
    }
}

impl Resampler24kTo16k {
    /// Construct a fresh 24 kHz → 16 kHz rational polyphase FIR downsampler.
    pub fn new() -> Self {
        let total_taps = RESAMPLER_TAPS_PER_PHASE * 2;
        let center = (total_taps as f64 - 1.0) * 0.5; // 15.5 (linear phase, mirror-symmetric branches)
        // Normalized cutoff in the 48 kHz upsampled domain: 7.2 kHz / 48 kHz = 0.15 (< 1/6 Nyquist).
        let cutoff = 0.15_f64;

        let mut phase0 = [0.0_f64; RESAMPLER_TAPS_PER_PHASE];
        let mut phase1 = [0.0_f64; RESAMPLER_TAPS_PER_PHASE];
        let mut sum0 = 0.0_f64;
        let mut sum1 = 0.0_f64;

        for p in 0..total_taps {
            let x = p as f64 - center;
            let arg = 2.0 * PI * cutoff * x;
            let sinc = if x.abs() < 1e-12 {
                2.0 * cutoff
            } else {
                arg.sin() / (PI * x)
            };
            // Blackman window for strong stopband rejection (> 55 dB) and low passband ripple.
            let ratio = p as f64 / (total_taps - 1) as f64;
            let window = 0.42 - 0.5 * (2.0 * PI * ratio).cos() + 0.08 * (4.0 * PI * ratio).cos();
            let tap = sinc * window;
            if p.is_multiple_of(2) {
                phase0[p / 2] = tap;
                sum0 += tap;
            } else {
                phase1[p / 2] = tap;
                sum1 += tap;
            }
        }

        // Normalize each polyphase branch independently so DC gain is identically 1.0
        // with zero inter-phase ripple.
        for tap in &mut phase0 {
            *tap /= sum0;
        }
        for tap in &mut phase1 {
            *tap /= sum1;
        }

        Self {
            phase0,
            phase1,
            history: [0.0; RESAMPLER_TAPS_PER_PHASE],
            pending: [0.0; 3],
            pending_len: 0,
        }
    }

    /// Clear filter delay line and buffered partial triplet.
    pub fn reset(&mut self) {
        self.history.fill(0.0);
        self.pending.fill(0.0);
        self.pending_len = 0;
    }

    #[inline]
    fn push_history(&mut self, sample: f64) {
        self.history.copy_within(0..(RESAMPLER_TAPS_PER_PHASE - 1), 1);
        self.history[0] = sample;
    }

    #[inline]
    fn convolve(taps: &[f64; RESAMPLER_TAPS_PER_PHASE], hist: &[f64; RESAMPLER_TAPS_PER_PHASE]) -> f64 {
        let mut acc = 0.0_f64;
        for (h, x) in taps.iter().zip(hist.iter()) {
            acc += h * x;
        }
        acc
    }

    /// Process exactly one triplet `(x[3k], x[3k+1], x[3k+2])` at 24 kHz into two 16 kHz samples.
    #[inline]
    fn process_triplet(&mut self, x0: f64, x1: f64, x2: f64) -> (f64, f64) {
        // Phase 0 evaluates at upsampled index m = 6k: uses x[3k - j] (history after pushing x0).
        self.push_history(x0);
        let y0 = Self::convolve(&self.phase0, &self.history);

        // Phase 1 evaluates at upsampled index m = 6k + 3: uses x[3k + 1 - j] (history after pushing x1).
        self.push_history(x1);
        let y1 = Self::convolve(&self.phase1, &self.history);

        // Advance delay line with x[3k + 2] for the next triplet.
        self.push_history(x2);

        (y0, y1)
    }

    /// Downsample an arbitrary slice of 24 kHz `f32` samples to 16 kHz `f32`.
    ///
    /// For every 3 input samples (including carried-over samples from prior calls), emits
    /// exactly 2 output samples (`240 → 160` per 10 ms frame).
    pub fn process_f32(&mut self, input_24k: &[f32]) -> Vec<f32> {
        let total = self.pending_len + input_24k.len();
        let mut out = Vec::with_capacity((total / 3) * 2);

        for &sample in input_24k {
            self.pending[self.pending_len] = f64::from(sample);
            self.pending_len += 1;
            if self.pending_len == 3 {
                let (y0, y1) = self.process_triplet(self.pending[0], self.pending[1], self.pending[2]);
                out.push(y0 as f32);
                out.push(y1 as f32);
                self.pending_len = 0;
            }
        }
        out
    }

    /// Downsample an arbitrary slice of 24 kHz signed 16-bit PCM samples to 16 kHz `i16`.
    ///
    /// Converts `240` samples (10 ms at 24 kHz) into exactly `160` samples (10 ms at 16 kHz).
    pub fn process_i16(&mut self, input_24k: &[i16]) -> Vec<i16> {
        let total = self.pending_len + input_24k.len();
        let mut out = Vec::with_capacity((total / 3) * 2);

        for &sample in input_24k {
            self.pending[self.pending_len] = f64::from(sample);
            self.pending_len += 1;
            if self.pending_len == 3 {
                let (y0, y1) = self.process_triplet(self.pending[0], self.pending[1], self.pending[2]);
                out.push(quantize_f64_to_i16(y0));
                out.push(quantize_f64_to_i16(y1));
                self.pending_len = 0;
            }
        }
        out
    }

    /// Zero-allocation hot path converting one exact 10 ms 24 kHz frame (`240` samples) into
    /// one exact 10 ms 16 kHz frame (`160` samples).
    pub fn process_frame_240_to_160(
        &mut self,
        frame_24k: &[i16; SAMPLES_PER_10MS_24K],
        out_16k: &mut [i16; SAMPLES_PER_10MS_16K],
    ) {
        for (idx, chunk) in frame_24k.as_chunks::<3>().0.iter().enumerate() {
            let (y0, y1) =
                self.process_triplet(f64::from(chunk[0]), f64::from(chunk[1]), f64::from(chunk[2]));
            out_16k[idx * 2] = quantize_f64_to_i16(y0);
            out_16k[idx * 2 + 1] = quantize_f64_to_i16(y1);
        }
    }
}

#[inline]
fn quantize_f64_to_i16(sample: f64) -> i16 {
    sample.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16
}

/// Pure-Rust `aec3 0.5` Acoustic Echo Cancellation processor operating at 16 kHz mono
/// (`160`-sample 10 ms frames), paired with [`Resampler24kTo16k`] for 24 kHz TTS playback
/// reference ingestion.
pub struct SoftwareAecProcessor {
    aec_enabled: bool,
    aec: EchoCanceller3,
    render_buffer: AudioBuffer,
    capture_buffer: AudioBuffer,
    resampler: Resampler24kTo16k,
    render_pending_16k: Vec<i16>,
}

// SAFETY: `SoftwareAecProcessor` constructs `EchoCanceller3::new(...)`, which always uses the
// pure-Rust `BlockProcessor` backend (zero `Rc`/thread-local state; `aec3` only omits `+ Send`
// on its private `dyn BlockProcessorBackend` trait object for unit-test mocks). Exclusive `&mut`
// access is enforced by `Mutex<SoftwareAecProcessor>` whenever shared across threads.
unsafe impl Send for SoftwareAecProcessor {}

impl Default for SoftwareAecProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl SoftwareAecProcessor {
    /// Create a new `SoftwareAecProcessor` honoring `PRAISONAI_AEC_ENABLED` from the environment.
    pub fn new() -> Self {
        Self::with_config(AudioPipelineConfig::default())
    }

    /// Create a new `SoftwareAecProcessor` from explicit [`RuntimeFeatureFlags`].
    pub fn from_flags(flags: RuntimeFeatureFlags) -> Self {
        Self::with_config(AudioPipelineConfig::from_flags(flags))
    }

    /// Create a new `SoftwareAecProcessor` with explicit [`AudioPipelineConfig`].
    pub fn with_config(config: AudioPipelineConfig) -> Self {
        Self::with_aec_enabled(config.aec_enabled)
    }

    /// Create a new `SoftwareAecProcessor` with explicit AEC enablement toggle.
    pub fn with_aec_enabled(aec_enabled: bool) -> Self {
        let aec = EchoCanceller3::new(
            EchoCanceller3Config::default(),
            AUDIO_IN_SAMPLE_RATE_HZ as i32,
            1,
            1,
        );
        let rate = AUDIO_IN_SAMPLE_RATE_HZ as usize;
        let render_buffer = AudioBuffer::from_sample_rates(rate, 1, rate, 1, rate);
        let capture_buffer = AudioBuffer::from_sample_rates(rate, 1, rate, 1, rate);
        Self {
            aec_enabled,
            aec,
            render_buffer,
            capture_buffer,
            resampler: Resampler24kTo16k::new(),
            render_pending_16k: Vec::with_capacity(SAMPLES_PER_10MS_16K * 2),
        }
    }

    /// Returns `true` when pure-Rust `aec3` echo cancellation is active (`PRAISONAI_AEC_ENABLED != 0`).
    pub const fn is_aec_enabled(&self) -> bool {
        self.aec_enabled
    }

    /// Dynamically toggle AEC cancellation vs clean pass-through.
    pub fn set_aec_enabled(&mut self, enabled: bool) {
        self.aec_enabled = enabled;
    }

    /// Provide an external render-to-capture acoustic/buffer delay hint (in milliseconds).
    pub fn set_audio_buffer_delay_ms(&mut self, delay_ms: i32) {
        self.aec.set_audio_buffer_delay(delay_ms);
    }

    /// Return the latest `aec3` internal metrics snapshot.
    pub fn metrics(&self) -> AecMetrics {
        let m = self.aec.metrics();
        AecMetrics {
            echo_return_loss_db: m.echo_return_loss,
            echo_return_loss_enhancement_db: m.echo_return_loss_enhancement,
            delay_ms: m.delay_ms,
        }
    }

    /// Reset internal `aec3` adaptive filter state and resampler history.
    pub fn reset(&mut self) {
        self.aec = EchoCanceller3::new(
            EchoCanceller3Config::default(),
            AUDIO_IN_SAMPLE_RATE_HZ as i32,
            1,
            1,
        );
        self.resampler.reset();
        self.render_pending_16k.clear();
    }

    /// Downsample 24 kHz TTS speaker playback reference to 16 kHz and feed `aec3`'s render path.
    pub fn feed_render_24k(&mut self, pcm24k: &[i16]) {
        if pcm24k.is_empty() {
            return;
        }
        let downsampled = self.resampler.process_i16(pcm24k);
        self.feed_render_16k(&downsampled);
    }

    /// Feed 16 kHz mono render reference samples directly into `aec3`'s render analysis path.
    pub fn feed_render_16k(&mut self, pcm16k: &[i16]) {
        if pcm16k.is_empty() {
            return;
        }
        self.render_pending_16k.extend_from_slice(pcm16k);
        let full_frames = self.render_pending_16k.len() / SAMPLES_PER_10MS_16K;
        if full_frames == 0 {
            return;
        }
        for frame_idx in 0..full_frames {
            let start = frame_idx * SAMPLES_PER_10MS_16K;
            let frame = &self.render_pending_16k[start..start + SAMPLES_PER_10MS_16K];
            let dest = self.render_buffer.channel_mut(0);
            for (dst, &src) in dest.iter_mut().zip(frame.iter()) {
                *dst = f32::from(src);
            }
            self.aec.analyze_render(&mut self.render_buffer);
        }
        let consumed = full_frames * SAMPLES_PER_10MS_16K;
        self.render_pending_16k.drain(..consumed);
    }

    /// Process 16 kHz mono microphone capture samples through pure-Rust `aec3`.
    ///
    /// When `PRAISONAI_AEC_ENABLED=0` (`!self.aec_enabled`), performs a bit-exact pass-through
    /// without altering samples.
    pub fn process_capture_16k(&mut self, mic16k: &[i16]) -> Vec<i16> {
        if mic16k.is_empty() || !self.aec_enabled {
            return mic16k.to_vec();
        }

        let mut out = Vec::with_capacity(mic16k.len());
        let (chunks, rem) = mic16k.as_chunks::<SAMPLES_PER_10MS_16K>();
        for chunk in chunks {
            let dest = self.capture_buffer.channel_mut(0);
            for (dst, &src) in dest.iter_mut().zip(chunk.iter()) {
                *dst = f32::from(src);
            }
            self.aec.analyze_capture(&mut self.capture_buffer);
            self.aec.process_capture(&mut self.capture_buffer, false);
            for &sample in self.capture_buffer.channel(0) {
                out.push(float_s16_to_s16(sample));
            }
        }

        if !rem.is_empty() {
            let dest = self.capture_buffer.channel_mut(0);
            dest.fill(0.0);
            for (dst, &src) in dest.iter_mut().zip(rem.iter()) {
                *dst = f32::from(src);
            }
            self.aec.analyze_capture(&mut self.capture_buffer);
            self.aec.process_capture(&mut self.capture_buffer, false);
            for &sample in &self.capture_buffer.channel(0)[..rem.len()] {
                out.push(float_s16_to_s16(sample));
            }
        }

        out
    }

    /// Measure Echo Return Loss Enhancement (ERLE) in decibels: `10 * log10(E_in / E_out)`.
    pub fn compute_erle_db(input_echo: &[i16], output_clean: &[i16]) -> f64 {
        compute_erle_db(input_echo, output_clean)
    }
}

/// Measure Echo Return Loss Enhancement (ERLE) in decibels: `10 * log10(E_in / E_out)`.
///
/// Returns `0.0` when `input_echo` has zero energy or either slice is empty, and caps
/// near-silent outputs at `120.0` dB so callers never observe `NaN` or `inf`.
pub fn compute_erle_db(input_echo: &[i16], output_clean: &[i16]) -> f64 {
    let n = input_echo.len().min(output_clean.len());
    if n == 0 {
        return 0.0;
    }
    let e_in: f64 = input_echo[..n]
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    if e_in <= 1e-12 {
        return 0.0;
    }
    let e_out: f64 = output_clean[..n]
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    if e_out <= 1e-12 {
        return 120.0;
    }
    (10.0 * (e_in / e_out).log10()).min(120.0)
}

/// Check whether a real-time audio stream callback has stalled beyond `threshold_ms`.
///
/// Used by the WASAPI/CoreAudio 3-second watchdog (`threshold_ms = 3_000`) to detect
/// silent callback stops after device hotplug, Bluetooth profile switches, or OS sleep.
pub const fn is_stream_stalled(last_callback_ms: u64, now_ms: u64, threshold_ms: u64) -> bool {
    threshold_ms > 0 && now_ms.saturating_sub(last_callback_ms) >= threshold_ms
}

/// Lock-free callback activity watchdog for automatic recovery on device change or sleep.
#[derive(Debug)]
pub struct ActivityWatchdog {
    threshold_ms: u64,
    last_callback_ms: AtomicU64,
}

impl Default for ActivityWatchdog {
    fn default() -> Self {
        Self::new(DEFAULT_WATCHDOG_STALL_THRESHOLD_MS)
    }
}

impl ActivityWatchdog {
    /// Construct a watchdog with the given stall threshold in milliseconds (default `3_000`).
    pub const fn new(threshold_ms: u64) -> Self {
        Self {
            threshold_ms,
            last_callback_ms: AtomicU64::new(0),
        }
    }

    /// Pure threshold helper matching `is_stream_stalled(last_callback_ms, now_ms, threshold_ms)`.
    pub const fn is_stream_stalled(last_callback_ms: u64, now_ms: u64, threshold_ms: u64) -> bool {
        is_stream_stalled(last_callback_ms, now_ms, threshold_ms)
    }

    /// Record a healthy audio callback heartbeat at `now_ms`.
    pub fn record_callback(&self, now_ms: u64) {
        self.last_callback_ms.store(now_ms, Ordering::Release);
    }

    /// Return the most recently recorded callback timestamp (in ms).
    pub fn last_callback_ms(&self) -> u64 {
        self.last_callback_ms.load(Ordering::Acquire)
    }

    /// Return the configured stall threshold (in ms).
    pub const fn threshold_ms(&self) -> u64 {
        self.threshold_ms
    }

    /// Return `true` when elapsed time since the last recorded callback reached `threshold_ms`.
    pub fn is_stalled(&self, now_ms: u64) -> bool {
        let last = self.last_callback_ms();
        is_stream_stalled(last, now_ms, self.threshold_ms)
    }
}

#[derive(Debug, Clone)]
struct TaggedPlaybackFrame {
    generation: u64,
    samples_24k: Vec<i16>,
}

/// Shared duplex audio coordination state supporting instant barge-in cancellation,
/// WASAPI/CoreAudio 3-second stall watchdogs, and macOS discrete-mic channel mapping.
#[derive(Debug)]
pub struct AudioDuplexState {
    /// Monotonic generation counter incremented atomically on every barge-in flush.
    pub playback_generation: AtomicU64,
    /// Watchdog tracking microphone capture callback liveness (3 s default).
    pub input_watchdog: ActivityWatchdog,
    /// Watchdog tracking speaker playback callback liveness (3 s default).
    pub output_watchdog: ActivityWatchdog,
    /// Discrete microphone channel map (defaults to `[0]` on macOS CoreAudio).
    pub mic_channel_map: [usize; 1],
    playback_queue: Mutex<VecDeque<TaggedPlaybackFrame>>,
    max_queued_frames: usize,
    dropped_stale_frames: AtomicU64,
}

impl Default for AudioDuplexState {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioDuplexState {
    /// Construct a new [`AudioDuplexState`] with default 3-second watchdogs and `channel_map = [0]`.
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_MAX_PLAYBACK_QUEUE_FRAMES)
    }

    /// Construct a new [`AudioDuplexState`] with an explicit bounded playback queue capacity.
    pub fn with_capacity(max_queued_frames: usize) -> Self {
        let cap = max_queued_frames.max(1);
        Self {
            playback_generation: AtomicU64::new(0),
            input_watchdog: ActivityWatchdog::default(),
            output_watchdog: ActivityWatchdog::default(),
            mic_channel_map: MACOS_DISCRETE_MIC_CHANNEL_MAP,
            playback_queue: Mutex::new(VecDeque::with_capacity(cap.min(256))),
            max_queued_frames: cap,
            dropped_stale_frames: AtomicU64::new(0),
        }
    }

    /// Return the current active playback generation.
    pub fn current_generation(&self) -> u64 {
        self.playback_generation.load(Ordering::Acquire)
    }

    /// Atomically increment [`Self::playback_generation`] and drop all stale queued
    /// `Pcm24kOut` frames immediately when the user speaks (barge-in).
    ///
    /// Returns the new active generation.
    pub fn flush_barge_in(&self) -> u64 {
        let new_gen = self.playback_generation.fetch_add(1, Ordering::AcqRel) + 1;
        if let Ok(mut queue) = self.playback_queue.lock() {
            let dropped = queue.len() as u64;
            queue.clear();
            if dropped > 0 {
                self.dropped_stale_frames
                    .fetch_add(dropped, Ordering::Relaxed);
            }
        }
        new_gen
    }

    /// Enqueue a 24 kHz playback chunk tagged with `generation`.
    ///
    /// Immediately rejects and counts chunks whose `generation` lags behind
    /// [`Self::playback_generation`]. Returns `true` if queued, `false` if dropped as stale.
    pub fn enqueue_playback_24k(&self, generation: u64, samples_24k: Vec<i16>) -> bool {
        if generation != self.current_generation() {
            self.dropped_stale_frames.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if let Ok(mut queue) = self.playback_queue.lock() {
            // Re-check generation under lock to avoid racing with concurrent `flush_barge_in()`.
            if generation != self.current_generation() {
                self.dropped_stale_frames.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            while queue.len() >= self.max_queued_frames {
                queue.pop_front();
                self.dropped_stale_frames.fetch_add(1, Ordering::Relaxed);
            }
            queue.push_back(TaggedPlaybackFrame {
                generation,
                samples_24k,
            });
            true
        } else {
            false
        }
    }

    /// Decode a wire [`MediaFrame`] (`Pcm24kOut = 0x03`) and enqueue it under `generation`.
    pub fn enqueue_playback_media_frame(
        &self,
        generation: u64,
        frame: &MediaFrame,
    ) -> Result<bool, FrameError> {
        let pcm24k = media_frame_to_pcm24k(frame)?;
        Ok(self.enqueue_playback_24k(generation, pcm24k))
    }

    /// Pop the next live 24 kHz playback chunk matching the current generation,
    /// discarding any stale frames whose generation no longer matches.
    pub fn pop_playback_24k(&self) -> Option<Vec<i16>> {
        let mut queue = self.playback_queue.lock().ok()?;
        // Read active generation INSIDE the queue lock so a concurrent `flush_barge_in()`
        // followed by `enqueue_playback_24k(new_gen)` can never cause a fresh frame to be
        // misclassified and dropped as stale.
        let active_gen = self.current_generation();
        while let Some(front) = queue.pop_front() {
            if front.generation == active_gen {
                return Some(front.samples_24k);
            }
            self.dropped_stale_frames.fetch_add(1, Ordering::Relaxed);
        }
        None
    }

    /// Number of playback frames currently waiting in the queue.
    pub fn queued_playback_frames(&self) -> usize {
        self.playback_queue.lock().map(|q| q.len()).unwrap_or(0)
    }

    /// Total number of stale or evicted playback frames dropped so far.
    pub fn dropped_stale_frames(&self) -> u64 {
        self.dropped_stale_frames.load(Ordering::Relaxed)
    }

    /// Convenience helper checking whether the input capture stream has stalled.
    pub fn is_input_stalled(&self, now_ms: u64) -> bool {
        self.input_watchdog.is_stalled(now_ms)
    }

    /// Convenience helper checking whether the output playback stream has stalled.
    pub fn is_output_stalled(&self, now_ms: u64) -> bool {
        self.output_watchdog.is_stalled(now_ms)
    }
}

/// Extract selected channels from an interleaved multi-channel `i16` buffer using `channel_map`.
///
/// On macOS CoreAudio discrete microphone devices, `channel_map = &[0]` extracts channel 0
/// cleanly without downmixing dead/silent or high-noise auxiliary channels.
pub fn extract_channel_map_i16(
    interleaved: &[i16],
    total_channels: usize,
    channel_map: &[usize],
) -> Vec<i16> {
    if total_channels == 0 || channel_map.is_empty() {
        return Vec::new();
    }
    let frames = interleaved.len() / total_channels;
    let mut out = Vec::with_capacity(frames * channel_map.len());
    for frame in interleaved.chunks_exact(total_channels) {
        for &ch in channel_map {
            if ch < total_channels {
                out.push(frame[ch]);
            }
        }
    }
    out
}

/// Extract selected channels from an interleaved multi-channel `f32` buffer using `channel_map`.
pub fn extract_channel_map_f32(
    interleaved: &[f32],
    total_channels: usize,
    channel_map: &[usize],
) -> Vec<f32> {
    if total_channels == 0 || channel_map.is_empty() {
        return Vec::new();
    }
    let frames = interleaved.len() / total_channels;
    let mut out = Vec::with_capacity(frames * channel_map.len());
    for frame in interleaved.chunks_exact(total_channels) {
        for &ch in channel_map {
            if ch < total_channels {
                out.push(frame[ch]);
            }
        }
    }
    out
}

/// Extract channel 0 (`MACOS_DISCRETE_MIC_CHANNEL_MAP = [0]`) from a multi-channel `i16` buffer.
pub fn extract_discrete_mic_channel0_i16(interleaved: &[i16], total_channels: usize) -> Vec<i16> {
    extract_channel_map_i16(interleaved, total_channels, &MACOS_DISCRETE_MIC_CHANNEL_MAP)
}

/// Extract channel 0 (`MACOS_DISCRETE_MIC_CHANNEL_MAP = [0]`) from a multi-channel `f32` buffer.
pub fn extract_discrete_mic_channel0_f32(interleaved: &[f32], total_channels: usize) -> Vec<f32> {
    extract_channel_map_f32(interleaved, total_channels, &MACOS_DISCRETE_MIC_CHANNEL_MAP)
}

/// Pack 16 kHz mono signed 16-bit PCM microphone samples into a wire [`MediaFrame`]
/// (`MediaFrameKind::Pcm16kIn = 0x02`, little-endian PCM16 payload).
pub fn pcm16k_to_media_frame(samples: &[i16], ts: f64, seq: u32) -> MediaFrame {
    let mut payload = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        payload.extend_from_slice(&sample.to_le_bytes());
    }
    MediaFrame {
        kind: MediaFrameKind::Pcm16kIn,
        timestamp: ts,
        seq,
        payload,
    }
}

/// Unpack a wire [`MediaFrame`] (`MediaFrameKind::Pcm16kIn = 0x02`) into 16 kHz `i16` samples.
pub fn media_frame_to_pcm16k(frame: &MediaFrame) -> Result<Vec<i16>, FrameError> {
    if frame.kind != MediaFrameKind::Pcm16kIn {
        return Err(FrameError::InvalidKind(frame.kind.as_byte()));
    }
    decode_pcm16_le_payload(frame)
}

/// Pack 24 kHz mono signed 16-bit PCM speaker playback samples into a wire [`MediaFrame`]
/// (`MediaFrameKind::Pcm24kOut = 0x03`, little-endian PCM16 payload).
pub fn pcm24k_to_media_frame(samples: &[i16], ts: f64, seq: u32) -> MediaFrame {
    let mut payload = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        payload.extend_from_slice(&sample.to_le_bytes());
    }
    MediaFrame {
        kind: MediaFrameKind::Pcm24kOut,
        timestamp: ts,
        seq,
        payload,
    }
}

/// Unpack a wire [`MediaFrame`] (`MediaFrameKind::Pcm24kOut = 0x03`) into 24 kHz `i16` samples.
pub fn media_frame_to_pcm24k(frame: &MediaFrame) -> Result<Vec<i16>, FrameError> {
    if frame.kind != MediaFrameKind::Pcm24kOut {
        return Err(FrameError::InvalidKind(frame.kind.as_byte()));
    }
    decode_pcm16_le_payload(frame)
}

fn decode_pcm16_le_payload(frame: &MediaFrame) -> Result<Vec<i16>, FrameError> {
    if !frame.timestamp.is_finite() {
        return Err(FrameError::NonFiniteTimestamp);
    }
    if !frame.payload.len().is_multiple_of(2) {
        return Err(FrameError::TooShort(frame.payload.len()));
    }
    let mut out = Vec::with_capacity(frame.payload.len() / 2);
    for chunk in frame.payload.as_chunks::<2>().0 {
        out.push(i16::from_le_bytes(*chunk));
    }
    Ok(out)
}

/// Metadata for an OS audio device discovered via pure-Rust `cpal 0.18`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub supports_input: bool,
    pub supports_output: bool,
    pub is_default_input: bool,
    pub is_default_output: bool,
}

/// Discover available OS audio devices via `cpal 0.18` (standard HAL/WASAPI/ALSA/PipeWire,
/// never macOS `VoiceProcessingIO`).
///
/// Gracefully returns `Ok(Vec::new())` or `Err(...)` on headless CI environments without
/// audio hardware or a running sound daemon.
pub fn list_audio_devices() -> Result<Vec<AudioDeviceInfo>, String> {
    let host = cpal::default_host();
    let default_in_id = host.default_input_device().and_then(|dev| dev.id().ok());
    let default_out_id = host.default_output_device().and_then(|dev| dev.id().ok());

    let devices = host
        .devices()
        .map_err(|err| format!("cpal audio device enumeration failed: {err}"))?;

    let mut result = Vec::new();
    for device in devices {
        let dev_id = device.id().ok();
        let id = dev_id
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_default();
        let name = device
            .description()
            .map(|desc| desc.name().to_string())
            .unwrap_or_else(|_| device.to_string());
        let is_default_input = dev_id.is_some() && dev_id == default_in_id;
        let is_default_output = dev_id.is_some() && dev_id == default_out_id;
        result.push(AudioDeviceInfo {
            id,
            name,
            supports_input: device.supports_input(),
            supports_output: device.supports_output(),
            is_default_input,
            is_default_output,
        });
    }
    Ok(result)
}

/// Linearly resample mono signed 16-bit PCM from `in_rate` Hz to `out_rate` Hz.
///
/// Handles standard OS hardware capture rates (`48_000` / `44_100` -> `16_000`) and
/// playback rates (`24_000` -> `48_000` / `44_100`) cleanly without panicking on empty
/// slices or zero rates.
pub fn resample_mono_i16(samples: &[i16], in_rate: u32, out_rate: u32) -> Vec<i16> {
    if samples.is_empty() || in_rate == 0 || out_rate == 0 {
        return Vec::new();
    }
    if in_rate == out_rate {
        return samples.to_vec();
    }

    let out_len = ((samples.len() as f64 * f64::from(out_rate)) / f64::from(in_rate))
        .round()
        .max(0.0) as usize;
    if out_len == 0 {
        return Vec::new();
    }

    let ratio = f64::from(in_rate) / f64::from(out_rate);
    let last_idx = samples.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = (i as f64) * ratio;
        let idx0 = (src_pos.floor() as usize).min(last_idx);
        let idx1 = (idx0 + 1).min(last_idx);
        let frac = (src_pos - idx0 as f64).clamp(0.0, 1.0);
        let interp =
            f64::from(samples[idx0]) * (1.0 - frac) + f64::from(samples[idx1]) * frac;
        out.push(quantize_f64_to_i16(interp));
    }
    out
}

/// Compute the normalized Root-Mean-Square (RMS) amplitude of mono `i16` PCM samples in `0.0..=1.0`.
pub fn compute_rms_i16(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let norm = f64::from(s) / 32_768.0;
            norm * norm
        })
        .sum();
    let rms = (sum_sq / samples.len() as f64).sqrt();
    (rms as f32).clamp(0.0, 1.0)
}

/// Runtime status snapshot of [`AudioDuplexEngine`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioEngineStatus {
    pub running: bool,
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    pub input_sample_rate: u32,
    pub output_sample_rate: u32,
    pub rms_level: f32,
    pub aec_enabled: bool,
    pub generation: u64,
    pub last_error: Option<String>,
}

#[derive(Debug, Default)]
struct EngineStatusMeta {
    running: bool,
    input_device: Option<String>,
    output_device: Option<String>,
    input_sample_rate: u32,
    output_sample_rate: u32,
    last_error: Option<String>,
}

struct AudioWorkerHandle {
    stop_tx: mpsc::Sender<()>,
    join_handle: thread::JoinHandle<()>,
}

struct AudioInitInfo {
    input_device: String,
    output_device: Option<String>,
    input_sample_rate: u32,
    output_sample_rate: u32,
    output_warning: Option<String>,
}

/// Thread-safe full-duplex pure-Rust audio engine (`cpal 0.18` + `aec3 0.5`).
///
/// Owns non-`Send` `cpal::Stream` handles on a dedicated background audio-owner thread so
/// `AudioDuplexEngine` itself is `Send + Sync` across macOS, Windows, and Linux.
pub struct AudioDuplexEngine {
    config: AudioPipelineConfig,
    state: Arc<AudioDuplexState>,
    aec: Arc<Mutex<SoftwareAecProcessor>>,
    rms_bits: Arc<AtomicU32>,
    mic_seq: Arc<AtomicU32>,
    meta: Arc<Mutex<EngineStatusMeta>>,
    worker: Mutex<Option<AudioWorkerHandle>>,
}

impl AudioDuplexEngine {
    /// Create a new [`AudioDuplexEngine`] configured with `config` (stopped until [`Self::start`]).
    pub fn new(config: AudioPipelineConfig) -> Self {
        Self {
            config,
            state: Arc::new(AudioDuplexState::new()),
            aec: Arc::new(Mutex::new(SoftwareAecProcessor::with_config(config))),
            rms_bits: Arc::new(AtomicU32::new(0.0_f32.to_bits())),
            mic_seq: Arc::new(AtomicU32::new(0)),
            meta: Arc::new(Mutex::new(EngineStatusMeta {
                running: false,
                input_device: None,
                output_device: None,
                input_sample_rate: config.input_sample_rate_hz,
                output_sample_rate: config.output_sample_rate_hz,
                last_error: None,
            })),
            worker: Mutex::new(None),
        }
    }

    /// Return a handle to the underlying [`AudioDuplexState`].
    pub fn state(&self) -> Arc<AudioDuplexState> {
        Arc::clone(&self.state)
    }

    /// Start full-duplex microphone capture and best-effort speaker playback on a dedicated
    /// audio-owner thread.
    ///
    /// Captured channel-0 audio is resampled to 16 kHz, buffered into exact 10 ms (`160`-sample)
    /// frames, processed through [`SoftwareAecProcessor::process_capture_16k`], and emitted via
    /// `on_mic_frame` as [`MediaFrameKind::Pcm16kIn`].
    pub fn start(
        &self,
        on_mic_frame: Arc<dyn Fn(MediaFrame) + Send + Sync>,
    ) -> Result<AudioEngineStatus, String> {
        let mut worker_guard = self
            .worker
            .lock()
            .map_err(|_| "audio engine worker lock poisoned".to_string())?;
        if worker_guard.is_some() {
            drop(worker_guard);
            return Ok(self.status());
        }

        let (init_tx, init_rx) = mpsc::sync_channel::<Result<AudioInitInfo, String>>(1);
        let (stop_tx, stop_rx) = mpsc::channel::<()>();

        let state = Arc::clone(&self.state);
        let aec = Arc::clone(&self.aec);
        let rms_bits = Arc::clone(&self.rms_bits);
        let mic_seq = Arc::clone(&self.mic_seq);
        let meta_for_err = Arc::clone(&self.meta);

        let join_handle = thread::Builder::new()
            .name("praisonai-audio-duplex".to_string())
            .spawn(move || {
                run_audio_duplex_worker(
                    state,
                    aec,
                    rms_bits,
                    mic_seq,
                    meta_for_err,
                    on_mic_frame,
                    init_tx,
                    stop_rx,
                );
            })
            .map_err(|err| format!("failed to spawn audio duplex thread: {err}"))?;

        match init_rx.recv() {
            Ok(Ok(info)) => {
                if let Ok(mut meta) = self.meta.lock() {
                    meta.running = true;
                    meta.input_device = Some(info.input_device);
                    meta.output_device = info.output_device;
                    meta.input_sample_rate = info.input_sample_rate;
                    meta.output_sample_rate = info.output_sample_rate;
                    meta.last_error = info.output_warning;
                }
                *worker_guard = Some(AudioWorkerHandle {
                    stop_tx,
                    join_handle,
                });
                drop(worker_guard);
                Ok(self.status())
            }
            Ok(Err(reason)) => {
                let _ = join_handle.join();
                if let Ok(mut meta) = self.meta.lock() {
                    meta.running = false;
                    meta.last_error = Some(reason.clone());
                }
                Err(reason)
            }
            Err(_) => {
                let _ = join_handle.join();
                let reason = "audio duplex thread exited unexpectedly during startup".to_string();
                if let Ok(mut meta) = self.meta.lock() {
                    meta.running = false;
                    meta.last_error = Some(reason.clone());
                }
                Err(reason)
            }
        }
    }

    /// Stop both input and output audio streams and join the audio-owner thread cleanly.
    pub fn stop(&self) -> AudioEngineStatus {
        if let Ok(mut worker_guard) = self.worker.lock() {
            if let Some(handle) = worker_guard.take() {
                let _ = handle.stop_tx.send(());
                drop(handle.stop_tx);
                let _ = handle.join_handle.join();
            }
        }
        self.rms_bits.store(0.0_f32.to_bits(), Ordering::Release);
        if let Ok(mut meta) = self.meta.lock() {
            meta.running = false;
        }
        self.status()
    }

    /// Dynamically enable or disable pure-Rust `aec3` echo cancellation.
    pub fn set_aec_enabled(&self, enabled: bool) {
        if let Ok(mut aec) = self.aec.lock() {
            aec.set_aec_enabled(enabled);
        }
    }

    /// Decode and enqueue a [`MediaFrameKind::Pcm24kOut`] playback frame under the current
    /// generation. Drops stale pre-barge-in frames whose non-zero `frame.seq` trails
    /// `self.state.current_generation()`. Returns the number of 24 kHz `i16` samples enqueued.
    pub fn enqueue_playback_media_frame(&self, frame: &MediaFrame) -> Result<usize, String> {
        let samples = media_frame_to_pcm24k(frame).map_err(|err| err.to_string())?;
        let count = samples.len();
        if count == 0 {
            return Ok(0);
        }
        let current_gen = self.state.current_generation();
        if frame.seq > 0 && u64::from(frame.seq) < current_gen {
            return Ok(0);
        }
        self.state.enqueue_playback_24k(current_gen, samples);
        Ok(count)
    }

    /// Enqueue raw little-endian 24 kHz mono signed 16-bit PCM bytes into the speaker queue.
    pub fn enqueue_playback_pcm24k(&self, pcm_le: &[u8]) {
        if pcm_le.len() < 2 {
            return;
        }
        let mut samples = Vec::with_capacity(pcm_le.len() / 2);
        for pair in pcm_le.as_chunks::<2>().0 {
            samples.push(i16::from_le_bytes(*pair));
        }
        if !samples.is_empty() {
            let gen = self.state.current_generation();
            self.state.enqueue_playback_24k(gen, samples);
        }
    }

    /// Flush all queued speaker playback immediately (barge-in) and return the new generation.
    pub fn flush_barge_in(&self) -> u64 {
        self.state.flush_barge_in()
    }

    /// Return the current [`AudioEngineStatus`] snapshot.
    pub fn status(&self) -> AudioEngineStatus {
        let meta = self.meta.lock().ok();
        let aec_enabled = self
            .aec
            .lock()
            .map(|a| a.is_aec_enabled())
            .unwrap_or(self.config.aec_enabled);
        let rms_level = f32::from_bits(self.rms_bits.load(Ordering::Acquire));
        let generation = self.state.current_generation();
        match meta {
            Some(m) => AudioEngineStatus {
                running: m.running,
                input_device: m.input_device.clone(),
                output_device: m.output_device.clone(),
                input_sample_rate: m.input_sample_rate,
                output_sample_rate: m.output_sample_rate,
                rms_level,
                aec_enabled,
                generation,
                last_error: m.last_error.clone(),
            },
            None => AudioEngineStatus {
                running: false,
                input_device: None,
                output_device: None,
                input_sample_rate: self.config.input_sample_rate_hz,
                output_sample_rate: self.config.output_sample_rate_hz,
                rms_level,
                aec_enabled,
                generation,
                last_error: Some("audio engine status lock poisoned".to_string()),
            },
        }
    }
}

impl Drop for AudioDuplexEngine {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

fn now_epoch_secs_and_ms() -> (f64, u64) {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| (d.as_secs_f64(), d.as_millis() as u64))
        .unwrap_or((0.0, 0))
}

fn device_display_name(device: &cpal::Device) -> String {
    device
        .description()
        .map(|desc| desc.name().to_string())
        .unwrap_or_else(|_| device.to_string())
}

#[allow(clippy::too_many_arguments)]
fn run_audio_duplex_worker(
    state: Arc<AudioDuplexState>,
    aec: Arc<Mutex<SoftwareAecProcessor>>,
    rms_bits: Arc<AtomicU32>,
    mic_seq: Arc<AtomicU32>,
    meta_for_err: Arc<Mutex<EngineStatusMeta>>,
    on_mic_frame: Arc<dyn Fn(MediaFrame) + Send + Sync>,
    init_tx: mpsc::SyncSender<Result<AudioInitInfo, String>>,
    stop_rx: mpsc::Receiver<()>,
) {
    let host = cpal::default_host();

    let input_device = match host.default_input_device() {
        Some(dev) => dev,
        None => {
            let _ = init_tx.send(Err("no default audio input device available".to_string()));
            return;
        }
    };
    let input_device_name = device_display_name(&input_device);
    let input_supported = match input_device.default_input_config() {
        Ok(cfg) => cfg,
        Err(err) => {
            let _ = init_tx.send(Err(format!(
                "failed to query default input config for '{input_device_name}': {err}"
            )));
            return;
        }
    };
    let input_format = input_supported.sample_format();
    let input_config: cpal::StreamConfig = input_supported.into();
    let input_sample_rate = input_config.sample_rate;
    let input_channels = usize::from(input_config.channels).max(1);

    let input_stream = match open_input_stream(
        &input_device,
        input_config,
        input_format,
        input_channels,
        input_sample_rate,
        Arc::clone(&state),
        Arc::clone(&aec),
        Arc::clone(&rms_bits),
        Arc::clone(&mic_seq),
        Arc::clone(&meta_for_err),
        on_mic_frame,
    ) {
        Ok(stream) => stream,
        Err(err) => {
            let _ = init_tx.send(Err(err));
            return;
        }
    };

    if let Err(err) = input_stream.play() {
        let _ = init_tx.send(Err(format!(
            "failed to start audio input stream on '{input_device_name}': {err}"
        )));
        return;
    }

    // Best-effort output stream: capture remains usable even if no speaker is attached.
    let mut output_device_name: Option<String> = None;
    let mut output_sample_rate: u32 = AUDIO_OUT_SAMPLE_RATE_HZ;
    let mut output_warning: Option<String> = None;
    let mut _output_stream: Option<cpal::Stream> = None;

    if let Some(output_device) = host.default_output_device() {
        let out_name = device_display_name(&output_device);
        match output_device.default_output_config() {
            Ok(out_supported) => {
                let out_format = out_supported.sample_format();
                let out_config: cpal::StreamConfig = out_supported.into();
                let out_rate = out_config.sample_rate;
                let out_channels = usize::from(out_config.channels).max(1);
                match open_output_stream(
                    &output_device,
                    out_config,
                    out_format,
                    out_channels,
                    out_rate,
                    Arc::clone(&state),
                    Arc::clone(&aec),
                    Arc::clone(&meta_for_err),
                ) {
                    Ok(stream) => match stream.play() {
                        Ok(()) => {
                            output_device_name = Some(out_name);
                            output_sample_rate = out_rate;
                            _output_stream = Some(stream);
                        }
                        Err(err) => {
                            output_warning = Some(format!(
                                "failed to start audio output stream on '{out_name}': {err}"
                            ));
                        }
                    },
                    Err(err) => {
                        output_warning = Some(err);
                    }
                }
            }
            Err(err) => {
                output_warning = Some(format!(
                    "failed to query default output config for '{out_name}': {err}"
                ));
            }
        }
    } else {
        output_warning = Some("no default audio output device available".to_string());
    }

    let _ = init_tx.send(Ok(AudioInitInfo {
        input_device: input_device_name,
        output_device: output_device_name,
        input_sample_rate,
        output_sample_rate,
        output_warning,
    }));

    // Park cleanly until `AudioDuplexEngine::stop()` signals shutdown, then drop both streams
    // on this owning thread.
    let _ = stop_rx.recv();
    drop(_output_stream);
    drop(input_stream);
}

#[allow(clippy::too_many_arguments)]
fn open_input_stream(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    sample_format: cpal::SampleFormat,
    channels: usize,
    in_rate: u32,
    state: Arc<AudioDuplexState>,
    aec: Arc<Mutex<SoftwareAecProcessor>>,
    rms_bits: Arc<AtomicU32>,
    mic_seq: Arc<AtomicU32>,
    meta_for_err: Arc<Mutex<EngineStatusMeta>>,
    on_mic_frame: Arc<dyn Fn(MediaFrame) + Send + Sync>,
) -> Result<cpal::Stream, String> {
    match sample_format {
        cpal::SampleFormat::F32 => build_typed_input_stream::<f32>(
            device,
            config,
            channels,
            in_rate,
            state,
            aec,
            rms_bits,
            mic_seq,
            meta_for_err,
            on_mic_frame,
        ),
        cpal::SampleFormat::I16 => build_typed_input_stream::<i16>(
            device,
            config,
            channels,
            in_rate,
            state,
            aec,
            rms_bits,
            mic_seq,
            meta_for_err,
            on_mic_frame,
        ),
        cpal::SampleFormat::U16 => build_typed_input_stream::<u16>(
            device,
            config,
            channels,
            in_rate,
            state,
            aec,
            rms_bits,
            mic_seq,
            meta_for_err,
            on_mic_frame,
        ),
        cpal::SampleFormat::I32 => build_typed_input_stream::<i32>(
            device,
            config,
            channels,
            in_rate,
            state,
            aec,
            rms_bits,
            mic_seq,
            meta_for_err,
            on_mic_frame,
        ),
        cpal::SampleFormat::F64 => build_typed_input_stream::<f64>(
            device,
            config,
            channels,
            in_rate,
            state,
            aec,
            rms_bits,
            mic_seq,
            meta_for_err,
            on_mic_frame,
        ),
        other => Err(format!("unsupported cpal input sample format: {other:?}")),
    }
}

#[inline(never)]
fn record_stream_error(meta_for_err: &Mutex<EngineStatusMeta>, prefix: &str, err: cpal::Error) {
    if let Ok(mut meta) = meta_for_err.lock() {
        meta.last_error = Some(format!("{prefix}: {err}"));
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn process_mono_capture_chunk(
    ch0: &[i16],
    in_rate: u32,
    state: &AudioDuplexState,
    aec: &Mutex<SoftwareAecProcessor>,
    rms_bits: &AtomicU32,
    mic_seq: &AtomicU32,
    pending_16k: &mut Vec<i16>,
    on_mic_frame: &(dyn Fn(MediaFrame) + Send + Sync),
) {
    let (ts_secs, now_ms) = now_epoch_secs_and_ms();
    state.input_watchdog.record_callback(now_ms);

    if ch0.is_empty() {
        return;
    }

    let resampled = resample_mono_i16(ch0, in_rate, AUDIO_IN_SAMPLE_RATE_HZ);
    pending_16k.extend_from_slice(&resampled);

    let full_chunks = pending_16k.len() / SAMPLES_PER_10MS_16K;
    if full_chunks == 0 {
        return;
    }

    for chunk_idx in 0..full_chunks {
        let start = chunk_idx * SAMPLES_PER_10MS_16K;
        let raw_chunk = &pending_16k[start..start + SAMPLES_PER_10MS_16K];
        let processed = match aec.lock() {
            Ok(mut proc) => proc.process_capture_16k(raw_chunk),
            Err(_) => raw_chunk.to_vec(),
        };
        let rms = compute_rms_i16(&processed);
        rms_bits.store(rms.to_bits(), Ordering::Release);
        let seq = mic_seq.fetch_add(1, Ordering::Relaxed);
        let frame = pcm16k_to_media_frame(&processed, ts_secs, seq);
        on_mic_frame(frame);
    }

    let consumed = full_chunks * SAMPLES_PER_10MS_16K;
    pending_16k.drain(..consumed);
}

#[inline(never)]
fn fill_mono_playback_chunk(
    frames_needed: usize,
    out_rate: u32,
    state: &AudioDuplexState,
    aec: &Mutex<SoftwareAecProcessor>,
    local_out: &mut VecDeque<i16>,
    last_gen: &mut u64,
    mono_out: &mut Vec<i16>,
) {
    let (_, now_ms) = now_epoch_secs_and_ms();
    state.output_watchdog.record_callback(now_ms);

    // Instant barge-in cutoff: clear any residual locally buffered samples whenever
    // playback_generation advances.
    let cur_gen = state.current_generation();
    if cur_gen != *last_gen {
        local_out.clear();
        *last_gen = cur_gen;
    }

    while local_out.len() < frames_needed {
        let Some(pcm24k) = state.pop_playback_24k() else {
            break;
        };
        if let Ok(mut proc) = aec.lock() {
            proc.feed_render_24k(&pcm24k);
        }
        let resampled = resample_mono_i16(&pcm24k, AUDIO_OUT_SAMPLE_RATE_HZ, out_rate);
        local_out.extend(resampled);
    }

    mono_out.clear();
    let avail = local_out.len().min(frames_needed);
    mono_out.reserve(avail);
    for _ in 0..avail {
        if let Some(s) = local_out.pop_front() {
            mono_out.push(s);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_typed_input_stream<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    channels: usize,
    in_rate: u32,
    state: Arc<AudioDuplexState>,
    aec: Arc<Mutex<SoftwareAecProcessor>>,
    rms_bits: Arc<AtomicU32>,
    mic_seq: Arc<AtomicU32>,
    meta_for_err: Arc<Mutex<EngineStatusMeta>>,
    on_mic_frame: Arc<dyn Fn(MediaFrame) + Send + Sync>,
) -> Result<cpal::Stream, String>
where
    T: cpal::SizedSample,
    i16: cpal::FromSample<T>,
{
    let mut pending_16k: Vec<i16> = Vec::with_capacity(SAMPLES_PER_10MS_16K * 4);
    let mut ch0_scratch: Vec<i16> = Vec::new();

    let err_fn = move |err: cpal::Error| {
        record_stream_error(&meta_for_err, "audio input stream error", err);
    };

    device
        .build_input_stream(
            config,
            move |data: &[T], _info: &cpal::InputCallbackInfo| {
                // Extract channel 0 (macOS discrete-mic safe, avoids dead auxiliary channels).
                ch0_scratch.clear();
                let frame_count = data.len() / channels;
                ch0_scratch.reserve(frame_count);
                for frame in data.chunks_exact(channels) {
                    ch0_scratch.push(i16::from_sample(frame[0]));
                }
                process_mono_capture_chunk(
                    &ch0_scratch,
                    in_rate,
                    &state,
                    &aec,
                    &rms_bits,
                    &mic_seq,
                    &mut pending_16k,
                    &*on_mic_frame,
                );
            },
            err_fn,
            None,
        )
        .map_err(|err| format!("failed to build audio input stream: {err}"))
}

#[allow(clippy::too_many_arguments)]
fn open_output_stream(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    sample_format: cpal::SampleFormat,
    channels: usize,
    out_rate: u32,
    state: Arc<AudioDuplexState>,
    aec: Arc<Mutex<SoftwareAecProcessor>>,
    meta_for_err: Arc<Mutex<EngineStatusMeta>>,
) -> Result<cpal::Stream, String> {
    match sample_format {
        cpal::SampleFormat::F32 => build_typed_output_stream::<f32>(
            device,
            config,
            channels,
            out_rate,
            state,
            aec,
            meta_for_err,
        ),
        cpal::SampleFormat::I16 => build_typed_output_stream::<i16>(
            device,
            config,
            channels,
            out_rate,
            state,
            aec,
            meta_for_err,
        ),
        cpal::SampleFormat::U16 => build_typed_output_stream::<u16>(
            device,
            config,
            channels,
            out_rate,
            state,
            aec,
            meta_for_err,
        ),
        cpal::SampleFormat::I32 => build_typed_output_stream::<i32>(
            device,
            config,
            channels,
            out_rate,
            state,
            aec,
            meta_for_err,
        ),
        cpal::SampleFormat::F64 => build_typed_output_stream::<f64>(
            device,
            config,
            channels,
            out_rate,
            state,
            aec,
            meta_for_err,
        ),
        other => Err(format!("unsupported cpal output sample format: {other:?}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_typed_output_stream<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    channels: usize,
    out_rate: u32,
    state: Arc<AudioDuplexState>,
    aec: Arc<Mutex<SoftwareAecProcessor>>,
    meta_for_err: Arc<Mutex<EngineStatusMeta>>,
) -> Result<cpal::Stream, String>
where
    T: cpal::SizedSample + cpal::FromSample<i16>,
{
    let mut local_out: VecDeque<i16> = VecDeque::with_capacity(SAMPLES_PER_10MS_24K * 8);
    let mut last_gen: u64 = state.current_generation();
    let mut mono_scratch: Vec<i16> = Vec::new();

    let err_fn = move |err: cpal::Error| {
        record_stream_error(&meta_for_err, "audio output stream error", err);
    };

    device
        .build_output_stream(
            config,
            move |data: &mut [T], _info: &cpal::OutputCallbackInfo| {
                let frames_needed = data.len() / channels;
                fill_mono_playback_chunk(
                    frames_needed,
                    out_rate,
                    &state,
                    &aec,
                    &mut local_out,
                    &mut last_gen,
                    &mut mono_scratch,
                );

                for (idx, frame) in data.chunks_exact_mut(channels).enumerate() {
                    let sample_out = match mono_scratch.get(idx) {
                        Some(&s) => T::from_sample(s),
                        None => T::EQUILIBRIUM,
                    };
                    frame.fill(sample_out);
                }
            },
            err_fn,
            None,
        )
        .map_err(|err| format!("failed to build audio output stream: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::ENV_AEC_ENABLED;

    /// Deterministic xorshift64 PRNG for repeatable broadband speech-like TTS test synthesis.
    struct XorShift64(u64);

    impl XorShift64 {
        fn new(seed: u64) -> Self {
            Self(seed.max(1))
        }

        fn next_f64(&mut self) -> f64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            // Uniform in [-1.0, 1.0].
            ((x as f64) / (u64::MAX as f64)) * 2.0 - 1.0
        }
    }

    /// Synthesize deterministic broadband speech-like 24 kHz TTS frames (modulated colored noise
    /// + speech-band harmonics) that persistently excite WebRTC AEC3 across the 16 kHz spectrum.
    fn synthesize_tts_24k(total_samples: usize, seed: u64) -> Vec<i16> {
        let mut rng = XorShift64::new(seed);
        let mut lp_state = 0.0_f64;
        let mut out = Vec::with_capacity(total_samples);
        for n in 0..total_samples {
            let t = n as f64 / f64::from(AUDIO_OUT_SAMPLE_RATE_HZ);
            // Syllabic amplitude envelope (~3.5 Hz) + rich broadband excitation.
            let env = 0.55 + 0.45 * (2.0 * PI * 3.5 * t).sin().abs();
            let white = rng.next_f64();
            // Gentle 1-pole speech-band shaping (< 6 kHz).
            lp_state = 0.35 * lp_state + 0.65 * white;
            let formant = 0.25 * (2.0 * PI * 320.0 * t).sin()
                + 0.20 * (2.0 * PI * 1_150.0 * t).sin();
            let sample = (env * (0.75 * lp_state + formant) * 14_000.0)
                .round()
                .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16;
            out.push(sample);
        }
        out
    }

    #[test]
    fn audio_pipeline_config_honors_aec_kill_switch() {
        let on = AudioPipelineConfig::from_flags(RuntimeFeatureFlags::default());
        assert!(on.aec_enabled);
        assert_eq!(on.input_sample_rate_hz, 16_000);
        assert_eq!(on.output_sample_rate_hz, 24_000);

        let off = AudioPipelineConfig::from_flags(RuntimeFeatureFlags {
            native_overlay: true,
            native_driver: true,
            aec_enabled: false,
        });
        assert!(!off.aec_enabled);
    }

    #[test]
    fn resampler_24k_to_16k_exact_length_dc_sine_and_stopband() {
        // 1. Exact 240 -> 160 frame length and streaming chunk invariance.
        let mut r_frame = Resampler24kTo16k::new();
        let mut r_chunked = Resampler24kTo16k::new();
        let frame_in: [i16; SAMPLES_PER_10MS_24K] = core::array::from_fn(|i| {
            let t = i as f64 / f64::from(AUDIO_OUT_SAMPLE_RATE_HZ);
            (10_000.0 * (2.0 * PI * 1_000.0 * t).sin()).round() as i16
        });
        let mut fixed_out = [0i16; SAMPLES_PER_10MS_16K];
        r_frame.process_frame_240_to_160(&frame_in, &mut fixed_out);
        assert_eq!(fixed_out.len(), SAMPLES_PER_10MS_16K);

        let mut streamed_out = Vec::new();
        for piece in frame_in.chunks(7) {
            streamed_out.extend(r_chunked.process_i16(piece));
        }
        assert_eq!(streamed_out.as_slice(), fixed_out.as_slice());

        // 2. Exact DC preservation after filter warm-up.
        let mut r_dc = Resampler24kTo16k::new();
        let dc_in = vec![12_345_i16; SAMPLES_PER_10MS_24K * 2];
        let dc_out = r_dc.process_i16(&dc_in);
        assert_eq!(dc_out.len(), SAMPLES_PER_10MS_16K * 2);
        for &s in &dc_out[24..] {
            assert!(
                (i32::from(s) - 12_345).abs() <= 1,
                "expected DC 12345 within 1 LSB, got {s}"
            );
        }

        // 3. 1 kHz sine amplitude & frequency preservation (passband).
        let mut r_sine = Resampler24kTo16k::new();
        let sine_24k: Vec<i16> = (0..(SAMPLES_PER_10MS_24K * 5))
            .map(|n| {
                let t = n as f64 / f64::from(AUDIO_OUT_SAMPLE_RATE_HZ);
                (16_000.0 * (2.0 * PI * 1_000.0 * t).sin()).round() as i16
            })
            .collect();
        let sine_16k = r_sine.process_i16(&sine_24k);
        assert_eq!(sine_16k.len(), SAMPLES_PER_10MS_16K * 5);
        // Steady-state RMS of a 16_000-amplitude sine is 16_000 / sqrt(2) ≈ 11_313.7.
        let steady = &sine_16k[64..];
        let rms = (steady.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>()
            / steady.len() as f64)
            .sqrt();
        let expected_rms = 16_000.0 / 2.0_f64.sqrt();
        let rel_err = ((rms - expected_rms) / expected_rms).abs();
        assert!(
            rel_err < 0.02,
            "1 kHz sine RMS drifted by {:.2}% (got {rms:.1}, expected {expected_rms:.1})",
            rel_err * 100.0
        );

        // 4. Stopband rejection: 10.5 kHz tone (above 8 kHz Nyquist) must be attenuated > 40 dB.
        let mut r_stop = Resampler24kTo16k::new();
        let high_24k: Vec<i16> = (0..(SAMPLES_PER_10MS_24K * 5))
            .map(|n| {
                let t = n as f64 / f64::from(AUDIO_OUT_SAMPLE_RATE_HZ);
                (16_000.0 * (2.0 * PI * 10_500.0 * t).sin()).round() as i16
            })
            .collect();
        let high_16k = r_stop.process_i16(&high_24k);
        let stop_rms = (high_16k[64..]
            .iter()
            .map(|&s| f64::from(s).powi(2))
            .sum::<f64>()
            / (high_16k.len() - 64) as f64)
            .sqrt();
        let atten_db = 20.0 * (expected_rms / stop_rms.max(1e-6)).log10();
        assert!(
            atten_db > 40.0,
            "expected > 40 dB stopband attenuation at 10.5 kHz, got {atten_db:.1} dB"
        );
    }

    #[test]
    fn aec3_live_convergence_achieves_high_erle_and_honors_kill_switch() {
        const TOTAL_FRAMES: usize = 200; // 2.0 seconds of 10 ms frames
        const DELAY_SAMPLES_16K: usize = 320; // 20 ms acoustic speaker -> mic propagation delay

        let tts_24k = synthesize_tts_24k(TOTAL_FRAMES * SAMPLES_PER_10MS_24K, 0xA3C3_2026_u64);

        // Independent acoustic path model: speaker DAC (24 kHz) -> air -> mic ADC (16 kHz).
        let mut room_resampler = Resampler24kTo16k::new();
        let speaker_at_16k = room_resampler.process_i16(&tts_24k);
        assert_eq!(speaker_at_16k.len(), TOTAL_FRAMES * SAMPLES_PER_10MS_16K);

        let mut mic_echo_16k = vec![0i16; speaker_at_16k.len()];
        for n in 0..speaker_at_16k.len() {
            let direct = if n >= DELAY_SAMPLES_16K {
                0.55 * f64::from(speaker_at_16k[n - DELAY_SAMPLES_16K])
            } else {
                0.0
            };
            let reflection = if n >= DELAY_SAMPLES_16K + 16 {
                0.15 * f64::from(speaker_at_16k[n - DELAY_SAMPLES_16K - 16])
            } else {
                0.0
            };
            mic_echo_16k[n] = quantize_f64_to_i16(direct + reflection);
        }

        // Active pure-Rust aec3 run.
        let mut aec = SoftwareAecProcessor::from_flags(RuntimeFeatureFlags::from_lookup(|_| None));
        assert!(aec.is_aec_enabled());

        let mut clean_all = Vec::with_capacity(mic_echo_16k.len());
        for f in 0..TOTAL_FRAMES {
            let r_start = f * SAMPLES_PER_10MS_24K;
            let c_start = f * SAMPLES_PER_10MS_16K;
            aec.feed_render_24k(&tts_24k[r_start..r_start + SAMPLES_PER_10MS_24K]);
            let cleaned =
                aec.process_capture_16k(&mic_echo_16k[c_start..c_start + SAMPLES_PER_10MS_16K]);
            assert_eq!(cleaned.len(), SAMPLES_PER_10MS_16K);
            clean_all.extend_from_slice(&cleaned);
        }

        // Evaluate ERLE across the converged second half (t = 1.0 s .. 2.0 s).
        let eval_start = 100 * SAMPLES_PER_10MS_16K;
        let erle_db =
            SoftwareAecProcessor::compute_erle_db(&mic_echo_16k[eval_start..], &clean_all[eval_start..]);
        assert!(
            erle_db >= 15.0,
            "expected converged pure-Rust aec3 ERLE >= 15 dB, measured {erle_db:.2} dB (metrics: {:?})",
            aec.metrics()
        );

        // Kill-switch test: PRAISONAI_AEC_ENABLED=0 cleanly bypasses AEC bit-for-bit.
        let disabled_flags = RuntimeFeatureFlags::from_lookup(|key| {
            if key == ENV_AEC_ENABLED {
                Some("0".to_string())
            } else {
                None
            }
        });
        let mut bypassed = SoftwareAecProcessor::from_flags(disabled_flags);
        assert!(!bypassed.is_aec_enabled());
        bypassed.feed_render_24k(&tts_24k[..SAMPLES_PER_10MS_24K]);
        let probe = &mic_echo_16k[eval_start..eval_start + SAMPLES_PER_10MS_16K];
        let passthrough = bypassed.process_capture_16k(probe);
        assert_eq!(passthrough, probe);
        assert!(compute_erle_db(probe, &passthrough).abs() < 1e-9);
    }

    #[test]
    fn duplex_state_atomic_generation_barge_in_flushes_stale_playback() {
        let state = AudioDuplexState::new();
        assert_eq!(state.current_generation(), 0);

        let chunk_a = vec![100_i16; SAMPLES_PER_10MS_24K];
        let chunk_b = vec![200_i16; SAMPLES_PER_10MS_24K];
        let chunk_c = vec![300_i16; SAMPLES_PER_10MS_24K];

        assert!(state.enqueue_playback_24k(0, chunk_a.clone()));
        assert!(state.enqueue_playback_24k(0, chunk_b));
        assert!(state.enqueue_playback_24k(0, chunk_c));
        assert_eq!(state.queued_playback_frames(), 3);

        // Pop one valid frame before barge-in.
        assert_eq!(state.pop_playback_24k(), Some(chunk_a));
        assert_eq!(state.queued_playback_frames(), 2);

        // User starts speaking -> instant barge-in flush drops remaining 2 stale chunks.
        let new_gen = state.flush_barge_in();
        assert_eq!(new_gen, 1);
        assert_eq!(state.current_generation(), 1);
        assert_eq!(state.queued_playback_frames(), 0);
        assert_eq!(state.dropped_stale_frames(), 2);
        assert_eq!(state.pop_playback_24k(), None);

        // Late-arriving chunk from stale generation 0 is rejected immediately.
        let late_frame = pcm24k_to_media_frame(&[42_i16; 16], 1.25, 99);
        assert!(!state
            .enqueue_playback_media_frame(0, &late_frame)
            .expect("valid Pcm24kOut media frame"));
        assert_eq!(state.dropped_stale_frames(), 3);

        // Fresh generation 1 frame queues and plays cleanly.
        assert!(state
            .enqueue_playback_media_frame(new_gen, &late_frame)
            .expect("valid Pcm24kOut media frame"));
        assert_eq!(state.pop_playback_24k(), Some(vec![42_i16; 16]));
    }

    #[test]
    fn pop_playback_reads_generation_under_lock_without_dropping_fresh_barge_in_frames() {
        use std::sync::Arc;

        let state = Arc::new(AudioDuplexState::new());
        // Simulate a pop racing directly against flush_barge_in() + enqueue_playback_24k(new_gen):
        // hold the playback_queue lock while a barge-in increments generation and queues a fresh
        // frame once unlocked, then verify repeated concurrent cycles never drop a fresh frame.
        for round in 1..=200u64 {
            let g = state.flush_barge_in();
            assert_eq!(g, round);
            assert!(state.enqueue_playback_24k(g, vec![round as i16; 4]));
            let popped = state.pop_playback_24k();
            assert_eq!(popped, Some(vec![round as i16; 4]));
        }
        assert_eq!(state.dropped_stale_frames(), 0);

        // Concurrent producer (flush + enqueue fresh) and consumer (pop) stress test:
        // once producer finishes, every fresh frame from the final generation must be poppable
        // and no frame from a newer generation may be counted as stale by an older snapshot.
        let s_prod = Arc::clone(&state);
        let producer = std::thread::spawn(move || {
            for i in 1..=250u64 {
                let g = s_prod.flush_barge_in();
                assert!(s_prod.enqueue_playback_24k(g, vec![i as i16; 4]));
                std::thread::yield_now();
            }
            let final_gen = s_prod.flush_barge_in();
            assert!(s_prod.enqueue_playback_24k(final_gen, vec![7777; 4]));
            final_gen
        });

        let mut saw_final = false;
        while !producer.is_finished() {
            if let Some(frame) = state.pop_playback_24k() {
                if frame == vec![7777; 4] {
                    saw_final = true;
                }
            }
            std::thread::yield_now();
        }
        let _final_gen = producer.join().expect("join producer");
        if !saw_final {
            assert_eq!(state.pop_playback_24k(), Some(vec![7777; 4]));
        }
    }

    #[test]
    fn wasapi_activity_watchdog_detects_3s_stall_and_recovers() {
        assert!(!is_stream_stalled(1_000, 3_999, 3_000));
        assert!(is_stream_stalled(1_000, 4_000, 3_000));
        assert!(is_stream_stalled(1_000, 8_500, 3_000));
        // Clock skew / non-monotonic timestamp must never falsely stall.
        assert!(!is_stream_stalled(5_000, 4_000, 3_000));

        let watchdog = ActivityWatchdog::default();
        assert_eq!(watchdog.threshold_ms(), DEFAULT_WATCHDOG_STALL_THRESHOLD_MS);
        watchdog.record_callback(10_000);
        assert!(!watchdog.is_stalled(12_999));
        assert!(watchdog.is_stalled(13_000));

        // After stream rebuild & new callback heartbeat, stall clears.
        watchdog.record_callback(13_050);
        assert!(!watchdog.is_stalled(13_500));
    }

    #[test]
    fn macos_discrete_mic_channel_map_extracts_channel_zero_cleanly() {
        // 4-channel CoreAudio capture buffer: ch0 = speech, ch1..3 = dead/saturated noise.
        let interleaved_i16 = vec![
            1_000, 0, i16::MAX, i16::MIN, // frame 0
            -2_000, 0, i16::MAX, i16::MIN, // frame 1
            3_000, 0, i16::MAX, i16::MIN, // frame 2
            -4_000, 0, i16::MAX, i16::MIN, // frame 3
        ];
        let mono_i16 = extract_discrete_mic_channel0_i16(&interleaved_i16, 4);
        assert_eq!(mono_i16, vec![1_000, -2_000, 3_000, -4_000]);

        let interleaved_f32 = vec![0.25, 0.0, 1.0, -1.0, -0.5, 0.0, 1.0, -1.0];
        let mono_f32 = extract_discrete_mic_channel0_f32(&interleaved_f32, 4);
        assert_eq!(mono_f32, vec![0.25, -0.5]);

        assert!(extract_discrete_mic_channel0_i16(&interleaved_i16, 0).is_empty());
    }

    #[test]
    fn pcm_media_frame_wire_roundtrip_and_validation() {
        let mic_samples: Vec<i16> = vec![-32_768, -1_234, 0, 1_234, 32_767];
        let in_frame = pcm16k_to_media_frame(&mic_samples, 12.5, 7);
        assert_eq!(in_frame.kind, MediaFrameKind::Pcm16kIn);
        assert_eq!(in_frame.kind.as_byte(), 0x02);
        let wire_in = in_frame.encode().expect("encode Pcm16kIn");
        let decoded_in = MediaFrame::decode(&wire_in).expect("decode Pcm16kIn");
        assert_eq!(
            media_frame_to_pcm16k(&decoded_in).expect("unpack Pcm16kIn"),
            mic_samples
        );
        assert!(matches!(
            media_frame_to_pcm24k(&decoded_in),
            Err(FrameError::InvalidKind(0x02))
        ));

        let spk_samples: Vec<i16> = vec![500, -500, 12_000, -12_000, 32_767, -32_768];
        let out_frame = pcm24k_to_media_frame(&spk_samples, 99.75, 42);
        assert_eq!(out_frame.kind, MediaFrameKind::Pcm24kOut);
        assert_eq!(out_frame.kind.as_byte(), 0x03);
        let wire_out = out_frame.encode().expect("encode Pcm24kOut");
        let decoded_out = MediaFrame::decode(&wire_out).expect("decode Pcm24kOut");
        assert_eq!(
            media_frame_to_pcm24k(&decoded_out).expect("unpack Pcm24kOut"),
            spk_samples
        );

        // Odd-length PCM16 payload must be rejected cleanly.
        let truncated = MediaFrame {
            kind: MediaFrameKind::Pcm24kOut,
            timestamp: 1.0,
            seq: 1,
            payload: vec![0x01, 0x02, 0x03],
        };
        assert_eq!(media_frame_to_pcm24k(&truncated), Err(FrameError::TooShort(3)));
    }

    #[test]
    fn cpal_list_audio_devices_handles_hardware_or_headless_ci_gracefully() {
        // Must never panic on developer machines or headless CI runners without audio hardware.
        match list_audio_devices() {
            Ok(devices) => {
                for dev in devices {
                    assert!(
                        dev.supports_input || dev.supports_output || !dev.name.is_empty(),
                        "unexpected empty device metadata: {dev:?}"
                    );
                }
            }
            Err(err) => {
                assert!(!err.is_empty());
            }
        }
    }

    #[test]
    fn resample_mono_i16_handles_48k_44100_16k_and_24k_48k() {
        assert!(resample_mono_i16(&[], 48_000, 16_000).is_empty());
        assert!(resample_mono_i16(&[100, 200], 0, 16_000).is_empty());
        assert!(resample_mono_i16(&[100, 200], 48_000, 0).is_empty());

        // Identity pass-through.
        let same = vec![10, -20, 30, -40];
        assert_eq!(resample_mono_i16(&same, 16_000, 16_000), same);

        // 48 kHz -> 16 kHz (3:1 exact: 480 samples / 10 ms -> 160 samples / 10 ms).
        let in_48k = vec![12_000_i16; 480];
        let out_16k = resample_mono_i16(&in_48k, 48_000, 16_000);
        assert_eq!(out_16k.len(), 160);
        assert!(out_16k.iter().all(|&s| s == 12_000));

        // 44.1 kHz -> 16 kHz (441 samples / 10 ms -> 160 samples / 10 ms).
        let in_441: Vec<i16> = (0..441)
            .map(|n| {
                let t = n as f64 / 44_100.0;
                (10_000.0 * (2.0 * PI * 500.0 * t).sin()).round() as i16
            })
            .collect();
        let out_from_441 = resample_mono_i16(&in_441, 44_100, 16_000);
        assert_eq!(out_from_441.len(), 160);
        assert!(compute_rms_i16(&out_from_441) > 0.15);

        // 24 kHz -> 48 kHz (1:2 upsample: 240 samples / 10 ms -> 480 samples / 10 ms).
        let in_24k: Vec<i16> = (0..240).map(|i| (i as i16) * 50).collect();
        let out_48k = resample_mono_i16(&in_24k, 24_000, 48_000);
        assert_eq!(out_48k.len(), 480);
        assert_eq!(out_48k[0], 0);
        assert_eq!(out_48k[1], 25);
        assert_eq!(out_48k[2], 50);

        // 24 kHz -> 44.1 kHz (240 samples -> 441 samples).
        let out_441 = resample_mono_i16(&vec![-5_000_i16; 240], 24_000, 44_100);
        assert_eq!(out_441.len(), 441);
        assert!(out_441.iter().all(|&s| s == -5_000));
    }

    #[test]
    fn compute_rms_i16_is_normalized_between_zero_and_one() {
        assert_eq!(compute_rms_i16(&[]), 0.0);
        assert_eq!(compute_rms_i16(&[0; 160]), 0.0);

        let full_neg = compute_rms_i16(&[i16::MIN; 160]);
        assert!((full_neg - 1.0).abs() < 1e-5);

        let half_dc = compute_rms_i16(&[16_384; 160]);
        assert!((half_dc - 0.5).abs() < 1e-4);

        // Full-scale sine has RMS = 1 / sqrt(2) ≈ 0.7071.
        let sine: Vec<i16> = (0..1600)
            .map(|n| (32_767.0 * (2.0 * PI * 400.0 * n as f64 / 16_000.0).sin()).round() as i16)
            .collect();
        let sine_rms = compute_rms_i16(&sine);
        assert!((sine_rms - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01);
    }

    #[test]
    fn audio_duplex_engine_is_send_sync_and_handles_enqueue_and_barge_in_without_hardware() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<AudioDuplexEngine>();

        let engine = AudioDuplexEngine::new(AudioPipelineConfig {
            input_sample_rate_hz: AUDIO_IN_SAMPLE_RATE_HZ,
            output_sample_rate_hz: AUDIO_OUT_SAMPLE_RATE_HZ,
            aec_enabled: true,
        });
        let initial = engine.status();
        assert!(!initial.running);
        assert!(initial.aec_enabled);
        assert_eq!(initial.generation, 0);
        assert_eq!(initial.rms_level, 0.0);

        // Enqueue via MediaFrame (Pcm24kOut).
        let pcm_frame = pcm24k_to_media_frame(&[1_000_i16; SAMPLES_PER_10MS_24K], 1.0, 1);
        let enqueued = engine
            .enqueue_playback_media_frame(&pcm_frame)
            .expect("enqueue valid Pcm24kOut frame");
        assert_eq!(enqueued, SAMPLES_PER_10MS_24K);
        assert_eq!(engine.state().queued_playback_frames(), 1);

        // Reject wrong MediaFrameKind cleanly.
        let wrong_frame = pcm16k_to_media_frame(&[100_i16; 10], 1.0, 2);
        assert!(engine.enqueue_playback_media_frame(&wrong_frame).is_err());

        // Enqueue raw LE PCM bytes.
        let mut raw_bytes = Vec::with_capacity(16);
        for s in [100_i16, -100, 200, -200] {
            raw_bytes.extend_from_slice(&s.to_le_bytes());
        }
        engine.enqueue_playback_pcm24k(&raw_bytes);
        assert_eq!(engine.state().queued_playback_frames(), 2);

        // Barge-in flush clears all queued frames and increments generation.
        let next_gen = engine.flush_barge_in();
        assert_eq!(next_gen, 1);
        assert_eq!(engine.state().queued_playback_frames(), 0);
        assert_eq!(engine.status().generation, 1);

        // Advance to generation 2 and verify stale `frame.seq < current_generation` is dropped,
        // while matching generation and untagged `seq == 0` frames are accepted.
        let gen2 = engine.flush_barge_in();
        assert_eq!(gen2, 2);
        let stale_frame = pcm24k_to_media_frame(&[2_000_i16; SAMPLES_PER_10MS_24K], 1.1, 1);
        assert_eq!(
            engine
                .enqueue_playback_media_frame(&stale_frame)
                .expect("stale frame returns Ok(0)"),
            0
        );
        assert_eq!(engine.state().queued_playback_frames(), 0);

        let fresh_frame = pcm24k_to_media_frame(&[3_000_i16; SAMPLES_PER_10MS_24K], 1.2, 2);
        assert_eq!(
            engine
                .enqueue_playback_media_frame(&fresh_frame)
                .expect("current-generation frame accepted"),
            SAMPLES_PER_10MS_24K
        );
        assert_eq!(engine.state().queued_playback_frames(), 1);

        let untagged_frame = pcm24k_to_media_frame(&[4_000_i16; SAMPLES_PER_10MS_24K], 1.3, 0);
        assert_eq!(
            engine
                .enqueue_playback_media_frame(&untagged_frame)
                .expect("untagged seq=0 frame accepted"),
            SAMPLES_PER_10MS_24K
        );
        assert_eq!(engine.state().queued_playback_frames(), 2);

        // Toggle AEC dynamically via set_aec_enabled.
        engine.set_aec_enabled(false);
        assert!(!engine.status().aec_enabled);
        engine.set_aec_enabled(true);
        assert!(engine.status().aec_enabled);

        // Idempotent stop when never started.
        let stopped = engine.stop();
        assert!(!stopped.running);
        assert_eq!(stopped.rms_level, 0.0);
    }

    #[test]
    fn default_playback_queue_capacity_holds_1024_frames_before_eviction() {
        assert_eq!(DEFAULT_MAX_PLAYBACK_QUEUE_FRAMES, 1024);
        let state = AudioDuplexState::new();
        for i in 0..DEFAULT_MAX_PLAYBACK_QUEUE_FRAMES {
            assert!(state.enqueue_playback_24k(0, vec![i as i16; 4]));
        }
        assert_eq!(
            state.queued_playback_frames(),
            DEFAULT_MAX_PLAYBACK_QUEUE_FRAMES
        );
        assert_eq!(state.dropped_stale_frames(), 0);

        // One more frame evicts the oldest frame (0) while preserving cap 1024.
        assert!(state.enqueue_playback_24k(0, vec![9999_i16; 4]));
        assert_eq!(
            state.queued_playback_frames(),
            DEFAULT_MAX_PLAYBACK_QUEUE_FRAMES
        );
        assert_eq!(state.dropped_stale_frames(), 1);
        assert_eq!(state.pop_playback_24k(), Some(vec![1_i16; 4]));
    }
}
