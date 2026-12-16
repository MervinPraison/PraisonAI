//! Pure-Rust full-duplex audio & `aec3` acoustic echo cancellation stub (implemented in PR 2C.4).
//!
//! Respects `PRAISONAI_AEC_ENABLED` (`RuntimeFeatureFlags::aec_enabled`) so operators can
//! bypass `aec3` echo cancellation at runtime without rebuilding.

use serde::{Deserialize, Serialize};

use crate::driver::RuntimeFeatureFlags;

/// Standard microphone capture sample rate (`PCM16_16k_in`, wire frame `0x02`).
pub const AUDIO_IN_SAMPLE_RATE_HZ: u32 = 16_000;

/// Standard speaker playback sample rate (`PCM16_24k_out`, wire frame `0x03`).
pub const AUDIO_OUT_SAMPLE_RATE_HZ: u32 = 24_000;

/// Configuration for the PR 2C.4 pure-Rust `cpal` + `aec3` duplex audio pipeline.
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
