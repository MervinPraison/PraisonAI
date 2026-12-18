//! Layer-2 Soak & Chaos Test Suite for `praisonai-computer-core`.
//!
//! Fast CI-runnable stress & chaos tests (target `< 3 s` total under `cargo test --workspace`)
//! covering:
//! 1. 60 FPS JPEG saturation + concurrent `stop`/preempt control-plane latency (`p95 < 10 ms`,
//!    `0` dropped control frames).
//! 2. Stalled-reader latest-wins backpressure + `MAX_VIDEO_FRAME_BYTES` (4 MiB) &
//!    `MAX_MEDIA_FRAME_BYTES` (16 MiB) enforcement (zero OOM).
//! 3. 50x Display hotplug & mixed-DPI (`1.0 -> 2.0 -> 1.25`) topology churn with `NORM1000`
//!    clamping and round-trip invariants.
//! 4. Permission-denial & auth-attack chaos (constant-time 256-bit token rejection, Origin
//!    allowlist, macOS `-3801` ScreenCaptureKit consent expiry, 4-state SkyLight TCC matrix,
//!    Windows SDDL injection rejection).
//! 5. Pure-Rust `aec3 0.5` loopback barge-in chaos (24 kHz TTS echo cancellation + near-end
//!    human speech preservation + atomic `playback_generation` barge-in flush).
//! 6. `#[ignore]` 10-minute nightly soak harness (`soak_60fps_ten_minute_nightly`).

use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use praisonai_computer_core::audio::{
    compute_erle_db, media_frame_to_pcm16k, pcm16k_to_media_frame, pcm24k_to_media_frame,
    AudioDuplexState, Resampler24kTo16k, SoftwareAecProcessor, AUDIO_IN_SAMPLE_RATE_HZ,
    AUDIO_OUT_SAMPLE_RATE_HZ, SAMPLES_PER_10MS_16K, SAMPLES_PER_10MS_24K,
};
use praisonai_computer_core::driver::{
    CaptureError, CapturedFrame, DisplayInfo, PermissionState, PixelFormat, RuntimeFeatureFlags,
};
use praisonai_computer_core::ipc::{
    build_user_sid_sddl, generate_token, generate_token_base64url, is_allowed_origin,
    read_wire_frame, token_matches, write_wire_frame, FrameError, JsonRpcRequest, MediaFrame,
    MediaFrameKind, WireChannel, WireError, WireFrame, ALLOWED_WEBVIEW_ORIGINS,
    MAX_MEDIA_FRAME_BYTES, MAX_VIDEO_FRAME_BYTES,
};
use praisonai_computer_core::macos::capture::{
    classify_sc_stream_error, SC_STREAM_ERROR_MISSING_ENTITLEMENTS, SC_STREAM_ERROR_USER_DECLINED,
};
use praisonai_computer_core::macos::permissions::classify_skylight_tcc_state;

/// Deterministic xorshift64 PRNG for repeatable chaos synthesis without external deps.
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() as f64) / (u64::MAX as f64)) * 2.0 - 1.0
    }
}

/// Build a synthetic RGBA/BGRA frame with moving content so each JPEG frame varies naturally.
fn build_synthetic_frame(seq: u32, width: u32, height: u32) -> CapturedFrame {
    let stride = (width as usize) * 4;
    let mut pixels = vec![0u8; stride * (height as usize)];
    let phase = (seq.wrapping_mul(17) & 0xff) as u8;
    for y in 0..(height as usize) {
        let row = y * stride;
        let gy = ((y as u32).wrapping_mul(3) as u8).wrapping_add(phase);
        for x in 0..(width as usize) {
            let idx = row + x * 4;
            pixels[idx] = ((x as u8).wrapping_add(phase)) ^ gy;
            pixels[idx + 1] = gy;
            pixels[idx + 2] = phase.wrapping_add((x >> 1) as u8);
            pixels[idx + 3] = 255;
        }
    }
    CapturedFrame {
        display_id: "display-primary".to_string(),
        width,
        height,
        stride,
        format: if seq.is_multiple_of(2) {
            PixelFormat::Rgba8
        } else {
            PixelFormat::Bgra8
        },
        pixels,
        timestamp_ms: 1_700_000_000_000 + u64::from(seq) * 16,
        scale_factor: 2.0,
    }
}

/// Enforce the hard 4 MiB video frame cap before queuing onto the media transport.
fn guard_video_frame_size(jpeg: &[u8]) -> Result<(), CaptureError> {
    if jpeg.len() > MAX_VIDEO_FRAME_BYTES {
        return Err(CaptureError::OversizedFrame {
            actual: jpeg.len(),
            max: MAX_VIDEO_FRAME_BYTES,
        });
    }
    Ok(())
}

/// Compute RMS amplitude of an `i16` PCM slice in `f64`.
fn rms_i16(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let energy: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s);
            v * v
        })
        .sum();
    (energy / samples.len() as f64).sqrt()
}

/// Compute nearest-rank percentile (e.g. `0.95` for p95) on a non-empty duration slice.
fn percentile_duration(samples: &mut [Duration], pct: f64) -> Duration {
    assert!(!samples.is_empty());
    samples.sort_unstable();
    let rank = ((samples.len() as f64) * pct).ceil() as usize;
    let idx = rank.saturating_sub(1).min(samples.len() - 1);
    samples[idx]
}

#[tokio::test]
async fn chaos_60fps_jpeg_saturation_and_preemption_latency() {
    const VIDEO_FRAMES: u32 = 300;
    const STOP_FRAMES: usize = 100;

    // Multiplexed async transport simulating desktop <-> sidecar IPC pipe.
    let (mut client_tx, mut server_rx) = tokio::io::duplex(256 * 1024);

    // Priority control-plane queue + video queue; writer always drains control frames first.
    let (stop_tx, mut stop_rx) = tokio::sync::mpsc::unbounded_channel::<(usize, Instant, WireFrame)>();
    let (video_tx, mut video_rx) = tokio::sync::mpsc::channel::<WireFrame>(8);

    // Record exact send timestamps by stop index so reader measures end-to-end wire latency.
    let send_times: Arc<std::sync::Mutex<Vec<Option<Instant>>>> =
        Arc::new(std::sync::Mutex::new(vec![None; STOP_FRAMES]));
    let send_times_writer = Arc::clone(&send_times);
    let send_times_reader = Arc::clone(&send_times);

    // Writer task: strictly prioritizes control (`stop`) wire frames ahead of saturated JPEG media.
    let writer_handle = tokio::spawn(async move {
        let mut stop_closed = false;
        let mut video_closed = false;
        while !stop_closed || !video_closed {
            // Drain all immediately queued preemption frames first (control-plane priority).
            while let Ok((idx, sent_at, frame)) = stop_rx.try_recv() {
                send_times_writer.lock().expect("lock send_times")[idx] = Some(sent_at);
                write_wire_frame(&mut client_tx, &frame)
                    .await
                    .expect("write prioritized stop frame");
            }

            tokio::select! {
                biased;
                maybe_stop = stop_rx.recv(), if !stop_closed => {
                    match maybe_stop {
                        Some((idx, sent_at, frame)) => {
                            send_times_writer.lock().expect("lock send_times")[idx] = Some(sent_at);
                            write_wire_frame(&mut client_tx, &frame)
                                .await
                                .expect("write stop frame");
                        }
                        None => stop_closed = true,
                    }
                }
                maybe_video = video_rx.recv(), if !video_closed => {
                    match maybe_video {
                        Some(frame) => {
                            write_wire_frame(&mut client_tx, &frame)
                                .await
                                .expect("write video frame");
                        }
                        None => video_closed = true,
                    }
                }
            }
        }
    });

    // Reader task: decodes every multiplexed frame and records preemption receive latencies.
    let reader_handle = tokio::spawn(async move {
        let mut video_count = 0u32;
        let mut stop_seen = vec![false; STOP_FRAMES];
        let mut stop_latencies = Vec::with_capacity(STOP_FRAMES);

        loop {
            match read_wire_frame(&mut server_rx).await {
                Ok(wire) => match wire.channel {
                    WireChannel::Rpc => {
                        let text = std::str::from_utf8(&wire.body).expect("utf-8 rpc");
                        let req = JsonRpcRequest::decode_ndjson(text).expect("decode stop rpc");
                        assert!(req.is_stop(), "expected stop method, got {}", req.method);
                        let sid = req
                            .params
                            .get("session_id")
                            .and_then(|v| v.as_str())
                            .expect("session_id string");
                        let idx: usize = sid
                            .strip_prefix("preempt-")
                            .expect("preempt prefix")
                            .parse()
                            .expect("numeric preempt index");
                        let sent_at = send_times_reader.lock().expect("lock send_times")[idx]
                            .expect("sent timestamp recorded");
                        stop_latencies.push(sent_at.elapsed());
                        stop_seen[idx] = true;
                    }
                    WireChannel::Media => {
                        let media = MediaFrame::decode(&wire.body).expect("decode media frame");
                        assert_eq!(media.kind, MediaFrameKind::Jpeg);
                        assert!(media.payload.len() <= MAX_VIDEO_FRAME_BYTES);
                        assert_eq!(&media.payload[..2], &[0xff, 0xd8], "JPEG SOI");
                        assert_eq!(
                            &media.payload[media.payload.len() - 2..],
                            &[0xff, 0xd9],
                            "JPEG EOI"
                        );
                        video_count += 1;
                    }
                },
                Err(WireError::Eof) => break,
                Err(err) => panic!("unexpected wire error during saturation chaos: {err}"),
            }
        }

        (video_count, stop_seen, stop_latencies)
    });

    // Dedicated capture/JPEG encoder thread (mirrors real ScreenCaptureKit/DXGI capture thread so
    // CPU-bound JPEG encoding never blocks the async IPC control-plane reactor).
    let (preempt_tick_tx, mut preempt_tick_rx) = tokio::sync::mpsc::unbounded_channel::<usize>();
    let encoder_thread = std::thread::spawn(move || {
        let mut stop_idx = 0usize;
        for seq in 0..VIDEO_FRAMES {
            let frame = build_synthetic_frame(seq, 240, 135);
            let jpeg = frame.encode_jpeg(72).expect("encode synthetic JPEG");
            guard_video_frame_size(&jpeg).expect("JPEG within 4 MiB cap");

            let media = MediaFrame {
                kind: MediaFrameKind::Jpeg,
                timestamp: f64::from(seq) / 60.0,
                seq,
                payload: jpeg,
            };
            let wire_video = WireFrame::media(&media).expect("wrap media wire frame");
            video_tx
                .blocking_send(wire_video)
                .expect("queue video wire frame");

            // Trigger 100 stop/preempt injections evenly across the 300-frame saturation burst.
            if seq.is_multiple_of(3) && stop_idx < STOP_FRAMES {
                preempt_tick_tx
                    .send(stop_idx)
                    .expect("signal stop injection");
                stop_idx += 1;
            }
        }
        assert_eq!(stop_idx, STOP_FRAMES);
    });

    // Inject prioritized `stop` frames on the async control plane as saturation progresses.
    while let Some(stop_idx) = preempt_tick_rx.recv().await {
        let stop_req = JsonRpcRequest::stop(format!("preempt-{stop_idx}"), "user_escape");
        let wire_stop = WireFrame::rpc_request(&stop_req).expect("encode stop wire frame");
        stop_tx
            .send((stop_idx, Instant::now(), wire_stop))
            .expect("queue prioritized stop frame");
        tokio::task::yield_now().await;
    }

    encoder_thread.join().expect("encoder thread clean exit");
    drop(stop_tx);

    writer_handle.await.expect("writer task clean exit");
    let (video_count, stop_seen, mut stop_latencies) =
        reader_handle.await.expect("reader task clean exit");

    assert_eq!(video_count, VIDEO_FRAMES, "all 300 video frames streamed");
    assert_eq!(
        stop_latencies.len(),
        STOP_FRAMES,
        "zero dropped preemption control frames"
    );
    assert!(
        stop_seen.iter().all(|&seen| seen),
        "every single injected stop frame was received"
    );

    let p95 = percentile_duration(&mut stop_latencies, 0.95);
    assert!(
        p95 < Duration::from_millis(10),
        "preemption latency p95 exceeded 10 ms budget: {p95:?}"
    );
}

#[tokio::test]
async fn chaos_stalled_reader_latest_wins_backpressure_and_4mib_cap() {
    const TOTAL_PRODUCED: u32 = 500;

    // 1. Hard 4 MiB video cap enforcement (prevents giant frame injection / OOM).
    let oversized_video = vec![0xABu8; MAX_VIDEO_FRAME_BYTES + 1];
    assert_eq!(
        guard_video_frame_size(&oversized_video),
        Err(CaptureError::OversizedFrame {
            actual: MAX_VIDEO_FRAME_BYTES + 1,
            max: MAX_VIDEO_FRAME_BYTES,
        })
    );

    // 2. Wire/Media 16 MiB cap enforcement at encode and decode boundaries.
    let oversized_media = MediaFrame {
        kind: MediaFrameKind::Jpeg,
        timestamp: 1.0,
        seq: 1,
        payload: vec![0u8; MAX_MEDIA_FRAME_BYTES],
    };
    assert!(matches!(
        oversized_media.encode(),
        Err(FrameError::Oversized {
            max: MAX_MEDIA_FRAME_BYTES,
            ..
        })
    ));
    let mut forged_wire_header = vec![WireChannel::Media.as_byte()];
    forged_wire_header.extend_from_slice(&((MAX_MEDIA_FRAME_BYTES as u32) + 1).to_be_bytes());
    assert!(matches!(
        WireFrame::decode(&forged_wire_header),
        Err(WireError::Oversized {
            max: MAX_MEDIA_FRAME_BYTES,
            ..
        })
    ));

    // 3. Stalled consumer + latest-wins 1-slot watch channel: zero unbounded queueing or OOM.
    let (latest_tx, mut latest_rx) = tokio::sync::watch::channel::<Option<MediaFrame>>(None);
    let overwritten_count = Arc::new(AtomicUsize::new(0));
    let peak_buffered_bytes = Arc::new(AtomicUsize::new(0));

    // Pre-encode a representative synthetic JPEG so we can saturate 500 frames rapidly.
    let base_jpeg = build_synthetic_frame(0, 320, 180)
        .encode_jpeg(72)
        .expect("encode base JPEG");
    assert!(base_jpeg.len() <= MAX_VIDEO_FRAME_BYTES);

    // Consumer intentionally stalls while producer blasts all 500 frames.
    for seq in 0..TOTAL_PRODUCED {
        let mut payload = base_jpeg.clone();
        // Mutate a comment-safe trailing marker byte? Keep valid JPEG and track seq in header.
        guard_video_frame_size(&payload).expect("within 4 MiB video cap");
        let frame_bytes = payload.len();
        peak_buffered_bytes.fetch_max(frame_bytes, Ordering::Relaxed);
        let frame = MediaFrame {
            kind: MediaFrameKind::Jpeg,
            timestamp: f64::from(seq) / 60.0,
            seq,
            payload: std::mem::take(&mut payload),
        };
        if latest_tx.borrow().is_some() {
            overwritten_count.fetch_add(1, Ordering::Relaxed);
        }
        latest_tx.send_replace(Some(frame));
    }

    // Consumer wakes up after stall: receives ONLY the latest frame, never 500 queued copies!
    latest_rx.changed().await.expect("latest frame available");
    let latest = latest_rx
        .borrow()
        .clone()
        .expect("latest-wins slot holds final frame");
    assert_eq!(latest.seq, TOTAL_PRODUCED - 1);
    assert!(peak_buffered_bytes.load(Ordering::Relaxed) <= MAX_VIDEO_FRAME_BYTES);
    assert_eq!(
        overwritten_count.load(Ordering::Relaxed),
        (TOTAL_PRODUCED - 1) as usize,
        "stale frames must be overwritten in place when consumer stalls"
    );
}

#[test]
fn chaos_50x_display_hotplug_and_mixed_dpi_norm1000_churn() {
    let mut rng = XorShift64::new(0xD15F_1A70_5050_u64);
    let dpi_cycle = [1.0_f64, 2.0_f64, 1.25_f64, 1.5_f64, 2.0_f64];
    let monitor_count_cycle = [1usize, 3, 2, 1, 3, 2];

    for churn in 0..50usize {
        let count = monitor_count_cycle[churn % monitor_count_cycle.len()];
        let mut displays = Vec::with_capacity(count);

        for m in 0..count {
            let scale = dpi_cycle[(churn + m) % dpi_cycle.len()];
            let (width_pt, height_pt) = match (churn + m) % 3 {
                0 => (1920.0, 1080.0),
                1 => (1512.0, 982.0),  // MacBook Pro 14" Retina logical pts
                _ => (1080.0, 1920.0), // Rotated portrait external display
            };
            let origin_x = match m {
                0 => 0.0,
                1 => -width_pt, // Left of primary (negative X origin)
                _ => 1920.0,    // Right of primary
            };
            let origin_y = match m {
                0 => 0.0,
                1 => -240.0, // Raised negative Y origin
                _ => 120.0,
            };

            displays.push(DisplayInfo {
                id: format!("display-{churn}-{m}"),
                numeric_id: (churn * 10 + m) as u32,
                name: format!("Monitor {m} @ {scale}x"),
                origin_x,
                origin_y,
                width_pt,
                height_pt,
                pixel_width: (width_pt * scale).round() as u32,
                pixel_height: (height_pt * scale).round() as u32,
                scale_factor: scale,
                is_primary: m == 0,
            });
        }

        // Verify NORM1000 round-trips and clamping across every monitor in the topology.
        for disp in &displays {
            let interior_probes = [
                (0.0, 0.0),
                (500.0, 500.0),
                (1000.0, 1000.0),
                (
                    ((rng.next_f64() + 1.0) * 500.0).clamp(0.0, 1000.0),
                    ((rng.next_f64() + 1.0) * 500.0).clamp(0.0, 1000.0),
                ),
            ];
            for (nx, ny) in interior_probes {
                let (px, py) = disp.norm1000_to_point(nx, ny);
                assert!(px.is_finite() && py.is_finite());
                let max_x = disp.origin_x + (disp.width_pt - 1.0 / disp.scale_factor.max(1.0)).max(0.0);
                let max_y = disp.origin_y + (disp.height_pt - 1.0 / disp.scale_factor.max(1.0)).max(0.0);
                assert!(
                    px >= disp.origin_x - 1e-6 && px <= max_x + 1e-6,
                    "point X {px} out of bounds for {disp:?}"
                );
                assert!(
                    py >= disp.origin_y - 1e-6 && py <= max_y + 1e-6,
                    "point Y {py} out of bounds for {disp:?}"
                );
                let (rx, ry) = disp.point_to_norm1000(px, py);
                let max_nx = ((max_x - disp.origin_x) / disp.width_pt) * 1000.0;
                let max_ny = ((max_y - disp.origin_y) / disp.height_pt) * 1000.0;
                let expected_rx = nx.min(max_nx);
                let expected_ry = ny.min(max_ny);
                assert!(
                    (rx - expected_rx).abs() < 1e-5,
                    "round-trip X drift: {rx} vs {expected_rx} (input {nx})"
                );
                assert!(
                    (ry - expected_ry).abs() < 1e-5,
                    "round-trip Y drift: {ry} vs {expected_ry} (input {ny})"
                );
            }

            // Adversarial out-of-range & non-finite coordinates clamp safely with zero panics.
            for (bad_x, bad_y) in [
                (-1000.0, -50.0),
                (1500.0, 9999.0),
                (f64::NAN, f64::INFINITY),
                (f64::NEG_INFINITY, f64::NAN),
            ] {
                let (px, py) = disp.norm1000_to_point(bad_x, bad_y);
                assert!(px.is_finite() && py.is_finite());
                assert!(px >= disp.origin_x && px <= disp.origin_x + disp.width_pt);
                assert!(py >= disp.origin_y && py <= disp.origin_y + disp.height_pt);

                let (clamped_nx, clamped_ny) = disp.point_to_norm1000(bad_x, bad_y);
                assert!((0.0..=1000.0).contains(&clamped_nx));
                assert!((0.0..=1000.0).contains(&clamped_ny));
            }
        }
    }
}

#[test]
fn chaos_permission_denial_and_auth_attack_vectors() {
    // 1. Constant-time 256-bit token rejection across single-nibble flips, truncations, and forged tokens.
    let hex_token = generate_token();
    assert_eq!(hex_token.len(), 64);
    assert!(token_matches(&hex_token, &hex_token));

    for pos in 0..hex_token.len() {
        let mut bytes = hex_token.as_bytes().to_vec();
        bytes[pos] = if bytes[pos] == b'0' { b'1' } else { b'0' };
        let mutated = String::from_utf8(bytes).expect("ascii hex");
        assert!(
            !token_matches(&hex_token, &mutated),
            "single-char flip at index {pos} must be rejected"
        );
    }
    assert!(!token_matches(&hex_token, &hex_token[..63]));
    assert!(!token_matches(&hex_token, &format!("{hex_token}0")));
    assert!(!token_matches(&hex_token, ""));
    assert!(!token_matches("", ""));
    assert!(!token_matches(&hex_token, &generate_token()));

    let b64_token = generate_token_base64url();
    assert_eq!(b64_token.len(), 43);
    assert!(token_matches(&b64_token, &b64_token));
    assert!(!token_matches(&b64_token, &generate_token_base64url()));

    // 2. Strict WebView Origin allowlist attack matrix.
    for allowed in ALLOWED_WEBVIEW_ORIGINS {
        assert!(is_allowed_origin(allowed));
    }
    for evil_origin in [
        "",
        "null",
        "file://",
        "http://localhost:3000",
        "http://127.0.0.1:8080",
        "https://evil.example",
        "tauri://localhost.evil.com",
        "https://tauri.localhost.attacker.io",
        "javascript:alert(1)",
    ] {
        assert!(
            !is_allowed_origin(evil_origin),
            "spoofed origin {evil_origin:?} must be rejected"
        );
    }

    // 3. macOS ScreenCaptureKit `-3801` monthly consent expiry & 4-state SkyLight TCC matrix.
    let expired = classify_sc_stream_error(SC_STREAM_ERROR_USER_DECLINED, 12_000);
    assert_eq!(expired, CaptureError::PermissionExpired(-3801));
    assert!(expired.to_string().contains("-3801"));
    assert_eq!(
        classify_sc_stream_error(SC_STREAM_ERROR_MISSING_ENTITLEMENTS, 12_000),
        CaptureError::PermissionDenied
    );

    assert_eq!(
        classify_skylight_tcc_state(true, false),
        PermissionState::RevokedButCached
    );
    assert!(PermissionState::RevokedButCached.needs_user_action());
    assert!(!PermissionState::RevokedButCached.is_usable());
    assert_eq!(
        classify_skylight_tcc_state(false, true),
        PermissionState::GrantedNeedsRestart
    );
    assert_eq!(
        classify_skylight_tcc_state(false, false),
        PermissionState::Denied
    );
    assert_eq!(
        classify_skylight_tcc_state(true, true),
        PermissionState::Granted
    );

    // 4. Windows SDDL DACL injection chaos.
    let valid_sddl = build_user_sid_sddl("S-1-5-21-3623811015-3361044348-30300820-1013")
        .expect("valid user SID");
    assert_eq!(
        valid_sddl,
        "D:P(A;;GA;;;SY)(A;;GA;;;S-1-5-21-3623811015-3361044348-30300820-1013)"
    );
    for injection in [
        "",
        "WD",
        "SY",
        "S-1-",
        "S-1-5",
        "S-2-5-18",
        "S-1-5-18)(A;;GA;;;WD",
        "S-1-5-21-1-2-3)(A;;FA;;;Everyone",
        "S-1-5-18;O:WD",
        "S-1-5-18\0",
        "S-1-5-18\n(A;;GA;;;WD)",
        "S-1-5-99999999999999999999",
    ] {
        assert!(
            build_user_sid_sddl(injection).is_err(),
            "SDDL injection payload {injection:?} must be rejected"
        );
    }
}

#[test]
fn chaos_pure_rust_aec3_loopback_barge_in_and_generation_flush() {
    const CONVERGE_FRAMES: usize = 150; // 1.5 s echo-only adaptation
    const BARGE_IN_FRAMES: usize = 60; // 0.6 s double-talk (TTS echo + near-end human speech)
    const TOTAL_FRAMES: usize = CONVERGE_FRAMES + BARGE_IN_FRAMES;
    const ECHO_DELAY_SAMPLES_16K: usize = 320; // 20 ms acoustic delay

    // Synthesize continuous 24 kHz TTS reference signal.
    let mut rng = XorShift64::new(0xBA46_E111_u64);
    let mut lp = 0.0_f64;
    let total_24k = TOTAL_FRAMES * SAMPLES_PER_10MS_24K;
    let mut tts_24k = Vec::with_capacity(total_24k);
    for n in 0..total_24k {
        let t = n as f64 / f64::from(AUDIO_OUT_SAMPLE_RATE_HZ);
        let env = 0.6 + 0.4 * (2.0 * PI * 3.0 * t).sin().abs();
        lp = 0.35 * lp + 0.65 * rng.next_f64();
        let v = env * (0.8 * lp + 0.2 * (2.0 * PI * 440.0 * t).sin()) * 13_000.0;
        tts_24k.push(v.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
    }

    // Acoustic room echo model at 16 kHz.
    let mut room_resampler = Resampler24kTo16k::new();
    let spk_16k = room_resampler.process_i16(&tts_24k);
    assert_eq!(spk_16k.len(), TOTAL_FRAMES * SAMPLES_PER_10MS_16K);

    // Near-end human voice burst during frames 150..210.
    let mut near_end_speech_16k = vec![0i16; spk_16k.len()];
    let barge_start_sample = CONVERGE_FRAMES * SAMPLES_PER_10MS_16K;
    for (offset, slot) in near_end_speech_16k[barge_start_sample..].iter_mut().enumerate() {
        let t = offset as f64 / f64::from(AUDIO_IN_SAMPLE_RATE_HZ);
        let speech_env = 0.7 + 0.3 * (2.0 * PI * 5.0 * t).sin();
        let voice = 0.45 * (2.0 * PI * 220.0 * t).sin()
            + 0.30 * (2.0 * PI * 660.0 * t).sin()
            + 0.15 * (2.0 * PI * 1_320.0 * t).sin()
            + 0.10 * (2.0 * PI * 2_100.0 * t).sin();
        let sample = (speech_env * voice * 12_000.0)
            .round()
            .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16;
        *slot = sample;
    }

    // Mix delayed/attenuated speaker echo with near-end speech burst.
    let mut echo_only_16k = vec![0i16; spk_16k.len()];
    let mut mic_capture_16k = vec![0i16; spk_16k.len()];
    for n in 0..spk_16k.len() {
        let echo = if n >= ECHO_DELAY_SAMPLES_16K {
            0.5 * f64::from(spk_16k[n - ECHO_DELAY_SAMPLES_16K])
        } else {
            0.0
        };
        let echo_i16 = echo
            .round()
            .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16;
        echo_only_16k[n] = echo_i16;
        mic_capture_16k[n] = echo_i16.saturating_add(near_end_speech_16k[n]);
    }

    let mut aec = SoftwareAecProcessor::from_flags(RuntimeFeatureFlags::default());
    let duplex = AudioDuplexState::new();
    let mut cleaned_all = Vec::with_capacity(mic_capture_16k.len());

    for f in 0..TOTAL_FRAMES {
        let r_start = f * SAMPLES_PER_10MS_24K;
        let c_start = f * SAMPLES_PER_10MS_16K;
        let tts_frame = &tts_24k[r_start..r_start + SAMPLES_PER_10MS_24K];

        // Enqueue 24 kHz TTS frames prior to barge-in.
        if f < CONVERGE_FRAMES {
            let out_wire = pcm24k_to_media_frame(tts_frame, f as f64 * 0.01, f as u32);
            assert!(duplex
                .enqueue_playback_media_frame(0, &out_wire)
                .expect("enqueue Pcm24kOut"));
        }

        // At exact barge-in onset, trigger atomic generation flush!
        if f == CONVERGE_FRAMES {
            assert!(duplex.queued_playback_frames() > 0);
            let new_gen = duplex.flush_barge_in();
            assert_eq!(new_gen, 1);
            assert_eq!(duplex.queued_playback_frames(), 0);
            assert!(duplex.dropped_stale_frames() >= CONVERGE_FRAMES as u64);
            // Late stale chunk from gen 0 is dropped immediately.
            assert!(!duplex.enqueue_playback_24k(0, tts_frame.to_vec()));
        }

        aec.feed_render_24k(tts_frame);
        let cleaned =
            aec.process_capture_16k(&mic_capture_16k[c_start..c_start + SAMPLES_PER_10MS_16K]);
        // Verify cleaned capture round-trips cleanly onto MediaFrame 0x02.
        let in_wire = pcm16k_to_media_frame(&cleaned, f as f64 * 0.01, f as u32);
        assert_eq!(
            media_frame_to_pcm16k(&in_wire).expect("unpack Pcm16kIn"),
            cleaned
        );
        cleaned_all.extend_from_slice(&cleaned);
    }

    // Phase 1 assertion: strong echo cancellation during converged echo-only window (frames 90..150).
    let echo_eval_start = 90 * SAMPLES_PER_10MS_16K;
    let echo_eval_end = CONVERGE_FRAMES * SAMPLES_PER_10MS_16K;
    let erle_db = compute_erle_db(
        &echo_only_16k[echo_eval_start..echo_eval_end],
        &cleaned_all[echo_eval_start..echo_eval_end],
    );
    assert!(
        erle_db >= 15.0,
        "expected echo-only ERLE >= 15 dB before barge-in, got {erle_db:.2} dB"
    );

    // Phase 2 assertion: near-end human speech burst energy is preserved cleanly during barge-in!
    let echo_residual_rms = rms_i16(&cleaned_all[echo_eval_start..echo_eval_end]);
    let barge_eval_start = (CONVERGE_FRAMES + 10) * SAMPLES_PER_10MS_16K;
    let barge_out_rms = rms_i16(&cleaned_all[barge_eval_start..]);
    let speech_ref_rms = rms_i16(&near_end_speech_16k[barge_eval_start..]);

    assert!(
        barge_out_rms > echo_residual_rms * 5.0,
        "expected barge-in speech RMS ({barge_out_rms:.1}) to clearly exceed echo residual ({echo_residual_rms:.1})"
    );
    assert!(
        barge_out_rms > speech_ref_rms * 0.25,
        "expected near-end speech energy preservation (got RMS {barge_out_rms:.1} vs ref {speech_ref_rms:.1})"
    );
}

/// Nightly 10-minute 60 FPS soak test combining video JPEG saturation, control-plane `stop`
/// preemption latency tracking, `aec3` audio frames, and display hotplug invariants.
///
/// Run manually or in nightly CI with:
/// `cargo test -p praisonai-computer-core --test soak_chaos -- --ignored soak_60fps_ten_minute_nightly`
#[tokio::test]
#[ignore = "10-minute nightly soak test; invoke explicitly with --ignored"]
async fn soak_60fps_ten_minute_nightly() {
    let soak_secs: u64 = std::env::var("PRAISONAI_SOAK_SECONDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600);
    let deadline = Instant::now() + Duration::from_secs(soak_secs);
    let frame_period = Duration::from_micros(16_667); // ~60 FPS

    let (mut tx, mut rx) = tokio::io::duplex(256 * 1024);
    let mut aec = SoftwareAecProcessor::from_flags(RuntimeFeatureFlags::default());
    let duplex = AudioDuplexState::new();
    let silent_24k = vec![0i16; SAMPLES_PER_10MS_24K];
    let silent_16k = vec![0i16; SAMPLES_PER_10MS_16K];

    let mut seq = 0u32;
    let mut preempt_latencies = Vec::new();
    let mut next_tick = Instant::now();

    while Instant::now() < deadline {
        let frame = build_synthetic_frame(seq, 320, 180);
        let jpeg = frame.encode_jpeg(72).expect("soak JPEG encode");
        guard_video_frame_size(&jpeg).expect("soak 4 MiB video cap");

        let media = MediaFrame {
            kind: MediaFrameKind::Jpeg,
            timestamp: f64::from(seq) / 60.0,
            seq,
            payload: jpeg,
        };
        let wire_media = WireFrame::media(&media).expect("wrap soak media");
        write_wire_frame(&mut tx, &wire_media)
            .await
            .expect("write soak media");
        let got_media = read_wire_frame(&mut rx).await.expect("read soak media");
        assert_eq!(got_media.channel, WireChannel::Media);

        // Exercise duplex AEC3 audio pipeline continuously alongside 60 FPS video.
        aec.feed_render_24k(&silent_24k);
        let _ = aec.process_capture_16k(&silent_16k);

        // Inject a preemption check every 60 frames (~1/sec) and enforce p95 < 10 ms.
        if seq.is_multiple_of(60) {
            let started = Instant::now();
            let stop_wire = WireFrame::rpc_request(&JsonRpcRequest::stop(
                format!("soak-stop-{seq}"),
                "watchdog",
            ))
            .expect("encode soak stop");
            write_wire_frame(&mut tx, &stop_wire)
                .await
                .expect("write soak stop");
            let got_stop = read_wire_frame(&mut rx).await.expect("read soak stop");
            assert_eq!(got_stop.channel, WireChannel::Rpc);
            let parsed = JsonRpcRequest::decode_ndjson(
                std::str::from_utf8(&got_stop.body).expect("utf-8 soak stop"),
            )
            .expect("decode soak stop");
            assert!(parsed.is_stop());
            preempt_latencies.push(started.elapsed());
            let _ = duplex.flush_barge_in();
        }

        seq = seq.wrapping_add(1);
        next_tick += frame_period;
        if let Some(sleep_dur) = next_tick.checked_duration_since(Instant::now()) {
            tokio::time::sleep(sleep_dur).await;
        }
    }

    assert!(seq > 0, "soak loop must process frames");
    assert!(!preempt_latencies.is_empty());
    let p95 = percentile_duration(&mut preempt_latencies, 0.95);
    assert!(
        p95 < Duration::from_millis(10),
        "nightly soak preemption p95 exceeded 10 ms: {p95:?}"
    );
}
