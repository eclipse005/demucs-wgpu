//! `HTDemucs` configuration and the derived layer table.
//!
//! The values mirror `demucs/htdemucs.py` defaults as instantiated by the two
//! checkpoints in scope (`htdemucs` / `955717e8` and `htdemucs_ft`): both ship
//! the identical architecture, and the HuggingFace `safetensors` metadata spells
//! it out in its `kwargs` entry.

use serde::Deserialize;

use crate::error::{Error, Result};

/// Architecture hyper-parameters that actually affect the forward pass.
///
/// Everything else in the checkpoint's `kwargs` is a training-time switch
/// (`wiener_iters`, `rescale`, `multi_freqs_depth`, the CAPE/sparse-attention
/// knobs) and is deliberately absent.
#[derive(Debug, Clone, PartialEq)]
pub struct HtdemucsConfig {
    pub sources: Vec<String>,
    pub audio_channels: usize,
    pub samplerate: usize,
    /// Training segment, in seconds. `int(segment * samplerate)` is the length
    /// `forward` pads every chunk to.
    pub segment: f64,
    pub channels: usize,
    pub growth: usize,
    pub nfft: usize,
    pub depth: usize,
    pub stride: usize,
    pub kernel_size: usize,
    pub context: usize,
    pub freq_emb: f64,
    pub emb_scale: f64,
    pub cac: bool,
    pub bottom_channels: usize,
    pub t_layers: usize,
    pub t_heads: usize,
    pub t_hidden_scale: f64,
    pub t_max_period: f64,
    pub t_weight_pos_embed: f64,
    /// `dconv_mode` from the reference's `htdemucs` kwargs: 3 adds a DConv
    /// branch to both encoder and decoder layers, 1 adds it only to encoders
    /// (used by the CDX'23 cinematic 3-stem checkpoint).
    pub dconv_mode: usize,
}

impl Default for HtdemucsConfig {
    fn default() -> Self {
        Self {
            sources: ["drums", "bass", "other", "vocals"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            audio_channels: 2,
            samplerate: 44100,
            segment: 39.0 / 5.0,
            channels: 48,
            growth: 2,
            nfft: 4096,
            depth: 4,
            stride: 4,
            kernel_size: 8,
            context: 1,
            freq_emb: 0.2,
            emb_scale: 10.0,
            cac: true,
            bottom_channels: 512,
            t_layers: 5,
            t_heads: 8,
            t_hidden_scale: 4.0,
            t_max_period: 10000.0,
            t_weight_pos_embed: 1.0,
            dconv_mode: 3,
        }
    }
}

/// The `kwargs` blob as it appears in a `safetensors` header.
///
/// Only the fields the forward needs are read; unknown ones are ignored so a
/// checkpoint with extra training switches still loads.
#[derive(Debug, Clone, Deserialize)]
struct RawKwargs {
    #[serde(default)]
    sources: Option<Vec<String>>,
    #[serde(default)]
    audio_channels: Option<usize>,
    #[serde(default)]
    samplerate: Option<usize>,
    #[serde(default)]
    segment: Option<FractionValue>,
    #[serde(default)]
    channels: Option<usize>,
    #[serde(default)]
    growth: Option<usize>,
    #[serde(default)]
    nfft: Option<usize>,
    #[serde(default)]
    depth: Option<usize>,
    #[serde(default)]
    stride: Option<usize>,
    #[serde(default)]
    kernel_size: Option<usize>,
    #[serde(default)]
    context: Option<usize>,
    #[serde(default)]
    freq_emb: Option<f64>,
    #[serde(default)]
    emb_scale: Option<f64>,
    #[serde(default)]
    cac: Option<bool>,
    #[serde(default)]
    bottom_channels: Option<usize>,
    #[serde(default)]
    t_layers: Option<usize>,
    #[serde(default)]
    t_heads: Option<usize>,
    #[serde(default)]
    t_hidden_scale: Option<f64>,
    #[serde(default)]
    t_max_period: Option<f64>,
    #[serde(default)]
    t_weight_pos_embed: Option<f64>,
    #[serde(default)]
    dconv_mode: Option<usize>,
}

/// `segment` is a `Fraction` in the checkpoint and a plain number in hand-written
/// configs, so accept both.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum FractionValue {
    Float(f64),
    Object { numerator: i64, denominator: i64 },
}

impl FractionValue {
    fn value(&self) -> f64 {
        match self {
            FractionValue::Float(v) => *v,
            FractionValue::Object {
                numerator,
                denominator,
            } => {
                if *denominator == 0 {
                    f64::NAN
                } else {
                    *numerator as f64 / *denominator as f64
                }
            }
        }
    }
}

fn python_usize(v: &crate::ckpt::pickle::Value, key: &str) -> Result<usize> {
    use crate::ckpt::pickle::Value;
    match v {
        Value::Int(i) if *i >= 0 => usize::try_from(*i).map_err(|_| {
            Error::Config(format!("kwargs.{key}: integer {i} overflows usize"))
        }),
        other => Err(Error::Config(format!(
            "kwargs.{key}: expected non-negative integer, got {other:?}"
        ))),
    }
}

fn python_f64(v: &crate::ckpt::pickle::Value, key: &str) -> Result<f64> {
    use crate::ckpt::pickle::Value;
    match v {
        Value::Int(i) => Ok(*i as f64),
        Value::Float(f) if f.is_finite() => Ok(*f),
        other => Err(Error::Config(format!(
            "kwargs.{key}: expected finite number, got {other:?}"
        ))),
    }
}

fn python_bool(v: &crate::ckpt::pickle::Value, key: &str) -> Result<bool> {
    use crate::ckpt::pickle::Value;
    match v {
        Value::Bool(b) => Ok(*b),
        other => Err(Error::Config(format!(
            "kwargs.{key}: expected bool, got {other:?}"
        ))),
    }
}

impl HtdemucsConfig {
    /// Reads the `kwargs` JSON blob out of a `safetensors` metadata entry.
    pub fn from_kwargs_json(text: &str) -> Result<Self> {
        let raw: RawKwargs = serde_json::from_str(text)
            .map_err(|e| Error::Config(format!("checkpoint kwargs are not valid JSON: {e}")))?;
        let mut config = HtdemucsConfig::default();
        if let Some(v) = raw.sources {
            config.sources = v;
        }
        if let Some(v) = raw.audio_channels {
            config.audio_channels = v;
        }
        if let Some(v) = raw.samplerate {
            config.samplerate = v;
        }
        if let Some(v) = raw.segment {
            config.segment = v.value();
        }
        if let Some(v) = raw.channels {
            config.channels = v;
        }
        if let Some(v) = raw.growth {
            config.growth = v;
        }
        if let Some(v) = raw.nfft {
            config.nfft = v;
        }
        if let Some(v) = raw.depth {
            config.depth = v;
        }
        if let Some(v) = raw.stride {
            config.stride = v;
        }
        if let Some(v) = raw.kernel_size {
            config.kernel_size = v;
        }
        if let Some(v) = raw.context {
            config.context = v;
        }
        if let Some(v) = raw.freq_emb {
            config.freq_emb = v;
        }
        if let Some(v) = raw.emb_scale {
            config.emb_scale = v;
        }
        if let Some(v) = raw.cac {
            config.cac = v;
        }
        if let Some(v) = raw.bottom_channels {
            config.bottom_channels = v;
        }
        if let Some(v) = raw.t_layers {
            config.t_layers = v;
        }
        if let Some(v) = raw.t_heads {
            config.t_heads = v;
        }
        if let Some(v) = raw.t_hidden_scale {
            config.t_hidden_scale = v;
        }
        if let Some(v) = raw.t_max_period {
            config.t_max_period = v;
        }
        if let Some(v) = raw.t_weight_pos_embed {
            config.t_weight_pos_embed = v;
        }
        if let Some(v) = raw.dconv_mode {
            config.dconv_mode = v;
        }
        Ok(config)
    }

    /// Reads the `kwargs` dictionary stored in a PyTorch `.th` checkpoint.
    /// Only the forward-relevant fields are used; unknown training switches
    /// are ignored.
    pub fn from_python_kwargs(value: &crate::ckpt::pickle::Value) -> Result<Self> {
        use crate::ckpt::pickle::Value;
        let Value::Dict(entries) = value else {
            return Err(Error::Config("checkpoint kwargs is not a dict".into()));
        };
        let mut config = Self::default();
        for (k, v) in entries {
            let Ok(key) = k.as_str() else { continue };
            match key {
                "sources" => {
                    let (Value::List(items) | Value::Tuple(items)) = v else {
                        return Err(Error::Config(format!(
                            "kwargs.sources: expected list or tuple, got {v:?}"
                        )));
                    };
                    if items.is_empty() {
                        return Err(Error::Config("kwargs.sources: must not be empty".into()));
                    }
                    let mut names = Vec::with_capacity(items.len());
                    for item in items {
                        let name = item
                            .as_str()
                            .map_err(|e| Error::Config(format!("kwargs.sources: {e}")))?;
                        if name.is_empty() {
                            return Err(Error::Config(
                                "kwargs.sources: source name must not be empty".into(),
                            ));
                        }
                        names.push(name.to_string());
                    }
                    config.sources = names;
                }
                "audio_channels" => config.audio_channels = python_usize(v, key)?,
                "samplerate" => config.samplerate = python_usize(v, key)?,
                "segment" => match v {
                    Value::None => {}
                    Value::Float(f) if f.is_finite() && *f > 0.0 => config.segment = *f,
                    Value::Int(i) if *i > 0 => config.segment = *i as f64,
                    other => {
                        return Err(Error::Config(format!(
                            "kwargs.segment: expected positive finite number or Fraction, got {other:?}"
                        )));
                    }
                },
                "channels" => config.channels = python_usize(v, key)?,
                "growth" => config.growth = python_usize(v, key)?,
                "nfft" => config.nfft = python_usize(v, key)?,
                "depth" => config.depth = python_usize(v, key)?,
                "stride" => config.stride = python_usize(v, key)?,
                "kernel_size" => config.kernel_size = python_usize(v, key)?,
                "context" => config.context = python_usize(v, key)?,
                "freq_emb" => config.freq_emb = python_f64(v, key)?,
                "emb_scale" => config.emb_scale = python_f64(v, key)?,
                "cac" => config.cac = python_bool(v, key)?,
                "bottom_channels" => config.bottom_channels = python_usize(v, key)?,
                "t_layers" => config.t_layers = python_usize(v, key)?,
                "t_heads" => config.t_heads = python_usize(v, key)?,
                "t_hidden_scale" => config.t_hidden_scale = python_f64(v, key)?,
                "t_max_period" => config.t_max_period = python_f64(v, key)?,
                "t_weight_pos_embed" => config.t_weight_pos_embed = python_f64(v, key)?,
                "dconv_mode" => config.dconv_mode = python_usize(v, key)?,
                _ => {}
            }
        }
        Ok(config)
    }

    pub fn hop_length(&self) -> usize {
        self.nfft / 4
    }

    /// `int(segment * samplerate)`: the length every chunk is padded to.
    pub fn training_length(&self) -> usize {
        (self.segment * self.samplerate as f64) as usize
    }

    /// Channels entering the transformer: the last encoder layer's output,
    /// `channels * growth^(depth-1)` (the bottleneck is not grown again).
    ///
    /// Call [`Self::validate`] first; `depth` must be at least 1.
    pub fn pre_transformer_channels(&self) -> usize {
        self.channels * self.growth.pow((self.depth - 1) as u32)
    }

    /// Transformer width (`bottom_channels` when positive, else the bottleneck width).
    pub fn transformer_channels(&self) -> usize {
        if self.bottom_channels > 0 {
            self.bottom_channels
        } else {
            self.pre_transformer_channels()
        }
    }

    /// Channels entering each encoder layer of the frequency branch, which is
    /// `audio_channels * 2` for `cac` and grows by `growth` per layer.
    pub fn freq_encoder_in(&self, index: usize) -> usize {
        let first = self.audio_channels * if self.cac { 2 } else { 1 };
        first * self.growth.pow(index as u32) / 1
    }

    pub fn arch(&self) -> Result<HtdemucsArch> {
        HtdemucsArch::from_config(self)
    }

    /// Rejects configurations outside the two supported checkpoints, rather than
    /// silently computing something else.
    pub fn validate(&self) -> Result<()> {
        let unsupported = |what: &str| {
            Err(Error::UnsupportedModel(format!(
                "htdemucs config: {what} is not supported by this port"
            )))
        };
        if self.samplerate == 0 {
            return Err(Error::Config("htdemucs config: samplerate must be > 0".into()));
        }
        if !self.segment.is_finite() || self.segment <= 0.0 {
            return Err(Error::Config(format!(
                "htdemucs config: segment must be finite and > 0, got {}",
                self.segment
            )));
        }
        if self.depth == 0 {
            return Err(Error::Config("htdemucs config: depth must be > 0".into()));
        }
        if self.channels == 0 || self.growth == 0 {
            return Err(Error::Config(
                "htdemucs config: channels and growth must be > 0".into(),
            ));
        }
        let exp = u32::try_from(self.depth - 1).map_err(|_| {
            Error::Config(format!("htdemucs config: depth {} overflows exponent", self.depth))
        })?;
        let pre_channels = self
            .growth
            .checked_pow(exp)
            .and_then(|g| self.channels.checked_mul(g))
            .ok_or_else(|| Error::Config("htdemucs config: bottleneck channels overflow".into()))?;
        let xf_channels = if self.bottom_channels > 0 {
            self.bottom_channels
        } else {
            pre_channels
        };
        if self.t_heads == 0 || xf_channels % self.t_heads != 0 {
            return Err(Error::Config(format!(
                "htdemucs config: transformer_channels ({xf_channels}) must be divisible by t_heads ({})",
                self.t_heads
            )));
        }
        if !self.cac {
            return unsupported("cac = false (magnitude masking)");
        }
        if self.nfft != 4096 {
            return unsupported("nfft != 4096");
        }
        if self.kernel_size != 8 || self.stride != 4 {
            return unsupported("kernel_size/stride other than 8/4");
        }
        if self.audio_channels != 2 {
            return unsupported("audio_channels != 2");
        }
        if self.sources.iter().any(|s| s.is_empty()) {
            return Err(Error::Config(
                "htdemucs config: source names must not be empty".into(),
            ));
        }
        for (i, name) in self.sources.iter().enumerate() {
            if self.sources[i + 1..].iter().any(|other| other == name) {
                return Err(Error::Config(format!(
                    "htdemucs config: duplicate source name `{name}`"
                )));
            }
        }
        if self.sources.len() != 4 && self.sources.len() != 3 {
            return unsupported("a source count other than 3 or 4");
        }
        if self.dconv_mode != 1 && self.dconv_mode != 3 {
            return unsupported("dconv_mode other than 1 or 3");
        }
        // The freq branch must still have more than one bin at the last layer,
        // otherwise `HEncLayer(empty=...)` kicks in and the two branches merge
        // inside the encoder, a topology this port does not implement.
        let mut freqs = self.nfft / 2;
        for _ in 0..self.depth {
            if freqs > 1 && freqs <= self.kernel_size {
                return unsupported("a `last_freq` layer (the branches would merge in the encoder)");
            }
            if freqs > 1 {
                freqs /= self.stride;
            }
        }
        Ok(())
    }
}

/// One entry of the derived encoder/decoder layer table.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerSpec {
    pub index: usize,
    /// True for the frequency branch (4-D tensors), false for the waveform one.
    pub freq: bool,
    /// Frequency bins entering this layer (frequency branch only).
    pub freqs_in: usize,
    pub chin: usize,
    pub chout: usize,
    pub kernel_size: usize,
    pub stride: usize,
    /// Padding applied by the convolution for the encoder, and the amount of the
    /// transposed convolution's output that is cropped away for the decoder.
    pub pad: usize,
    pub rewrite: bool,
    pub rewrite_context: usize,
    pub dconv: bool,
}

/// The full layer table plus the transformer's shape parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct HtdemucsArch {
    pub config: HtdemucsConfig,
    /// Encoder layers, index 0 (outermost, most frequency bins) first.
    pub encoder: Vec<LayerSpec>,
    /// Waveform encoder layers.
    pub tencoder: Vec<LayerSpec>,
    /// Decoder layers in *execution* order: `decoder[0]` is the innermost,
    /// mirroring `nn.ModuleList.insert(0, ...)`.
    pub decoder: Vec<LayerSpec>,
    pub tdecoder: Vec<LayerSpec>,
    /// Number of frequency bins at the bottleneck.
    pub bottleneck_freqs: usize,
    /// Channels at the bottleneck (frequency / waveform branch).
    pub bottleneck_channels: usize,
    pub bottleneck_channels_t: usize,
    /// Transformer width (`bottom_channels` when positive, else `pre_transformer_channels`).
    pub transformer_channels: usize,
    /// Input width of the channel up/down samplers (the bottleneck channel count).
    pub pre_transformer_channels: usize,
    pub transformer_hidden: usize,
    /// Channels of the final decoder output: `sources * audio_channels * 2`.
    pub output_channels: usize,
    /// `freq_emb` embedding rows.
    pub freq_emb_rows: usize,
}

impl HtdemucsArch {
    pub fn from_config(config: &HtdemucsConfig) -> Result<Self> {
        config.validate()?;
        let depth = config.depth;
        let stride = config.stride;
        let kernel_size = config.kernel_size;

        let mut freqs = config.nfft / 2;
        let mut chin = config.audio_channels;
        let mut chin_z = chin * if config.cac { 2 } else { 1 };
        let mut chout = config.channels;
        let mut chout_z = config.channels;

        let mut encoder = Vec::with_capacity(depth);
        let mut tencoder = Vec::with_capacity(depth);
        let mut decoder_specs = Vec::with_capacity(depth);
        let mut tdecoder_specs = Vec::with_capacity(depth);
        let mut freq_emb_rows = 0usize;

        for index in 0..depth {
            let freq = freqs > 1;
            debug_assert!(freq, "validate() rejects a bottleneck with freqs == 1");
            let (ker, stri) = (kernel_size, stride);
            let pad = ker / 4; // `pad=True` for every layer in this family
            encoder.push(LayerSpec {
                index,
                freq: true,
                freqs_in: freqs,
                chin: chin_z,
                chout: chout_z,
                kernel_size: ker,
                stride: stri,
                pad,
                rewrite: true,
                rewrite_context: 0,
                dconv: true,
            });
            tencoder.push(LayerSpec {
                index,
                freq: false,
                freqs_in: 1,
                chin,
                chout,
                kernel_size: ker,
                stride: stri,
                pad,
                rewrite: true,
                rewrite_context: 0,
                dconv: true,
            });

            if index == 0 {
                chin = config.audio_channels * config.sources.len();
                chin_z = chin * if config.cac { 2 } else { 1 };
            }
            decoder_specs.push(LayerSpec {
                index,
                freq: true,
                freqs_in: freqs / stride,
                chin: chout_z,
                chout: chin_z,
                kernel_size: ker,
                stride: stri,
                pad,
                rewrite: true,
                rewrite_context: config.context,
                dconv: config.dconv_mode == 3,
            });
            tdecoder_specs.push(LayerSpec {
                index,
                freq: false,
                freqs_in: 1,
                chin: chout,
                chout: chin,
                kernel_size: ker,
                stride: stri,
                pad,
                rewrite: true,
                rewrite_context: config.context,
                dconv: config.dconv_mode == 3,
            });

            if index == 0 {
                freq_emb_rows = freqs / stride;
            }
            chin = chout;
            chin_z = chout_z;
            chout = config.growth * chout;
            chout_z = config.growth * chout_z;
            freqs /= stride;
        }

        // `nn.ModuleList.insert(0, ...)` reverses the decoder's storage order.
        decoder_specs.reverse();
        tdecoder_specs.reverse();

        let bottleneck_channels = encoder.last().unwrap().chout;
        let bottleneck_channels_t = tencoder.last().unwrap().chout;
        let pre_transformer_channels = bottleneck_channels;
        let transformer_channels = if config.bottom_channels > 0 {
            config.bottom_channels
        } else {
            pre_transformer_channels
        };

        Ok(Self {
            config: config.clone(),
            encoder,
            tencoder,
            decoder: decoder_specs,
            tdecoder: tdecoder_specs,
            bottleneck_freqs: freqs,
            bottleneck_channels,
            bottleneck_channels_t,
            transformer_channels,
            pre_transformer_channels,
            transformer_hidden: (transformer_channels as f64 * config.t_hidden_scale) as usize,
            output_channels: config.sources.len() * config.audio_channels * 2,
            freq_emb_rows,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FT_KWARGS: &str = r#"{"sources": ["drums", "bass", "other", "vocals"], "audio_channels": 2, "samplerate": 44100, "segment": {"_type": "fraction", "numerator": 39, "denominator": 5}, "channels": 48, "channels_time": null, "growth": 2, "nfft": 4096, "wiener_iters": 0, "end_iters": 0, "wiener_residual": false, "cac": true, "depth": 4, "rewrite": true, "multi_freqs": [], "multi_freqs_depth": 3, "freq_emb": 0.2, "emb_scale": 10, "emb_smooth": true, "kernel_size": 8, "stride": 4, "time_stride": 2, "context": 1, "context_enc": 0, "norm_starts": 4, "norm_groups": 4, "dconv_mode": 3, "dconv_depth": 2, "dconv_comp": 8, "dconv_init": 0.001, "bottom_channels": 512, "t_layers": 5, "t_hidden_scale": 4.0, "t_heads": 8, "t_dropout": 0.02, "t_layer_scale": true, "t_gelu": true, "t_emb": "sin", "t_max_positions": 10000, "t_max_period": 10000.0, "t_weight_pos_embed": 1.0, "t_sparse_self_attn": false, "t_sparse_cross_attn": false, "t_cross_first": false, "rescale": 0.1}"#;

    #[test]
    fn the_checkpoint_kwargs_parse_into_the_expected_config() {
        let config = HtdemucsConfig::from_kwargs_json(FT_KWARGS).unwrap();
        assert_eq!(config, HtdemucsConfig::default());
        assert_eq!(config.training_length(), 343980);
        assert_eq!(config.hop_length(), 1024);
    }

    #[test]
    fn a_plain_float_segment_is_accepted() {
        let config = HtdemucsConfig::from_kwargs_json(r#"{"segment": 7.8}"#).unwrap();
        assert!((config.segment - 7.8).abs() < 1e-12);
    }

    #[test]
    fn the_layer_table_matches_the_reference_shapes() {
        let arch = HtdemucsConfig::default().arch().unwrap();
        let shapes: Vec<(usize, usize, usize, usize)> = arch
            .encoder
            .iter()
            .map(|l| (l.freqs_in, l.chin, l.chout, l.kernel_size))
            .collect();
        assert_eq!(
            shapes,
            vec![
                (2048, 4, 48, 8),
                (512, 48, 96, 8),
                (128, 96, 192, 8),
                (32, 192, 384, 8),
            ]
        );
        let time_shapes: Vec<(usize, usize)> = arch
            .tencoder
            .iter()
            .map(|l| (l.chin, l.chout))
            .collect();
        assert_eq!(time_shapes, vec![(2, 48), (48, 96), (96, 192), (192, 384)]);

        // Execution order: the deepest layer first, ending at the 16-channel
        // (4 sources x 2 channels x complex) output.
        let dec: Vec<(usize, usize)> = arch.decoder.iter().map(|l| (l.chin, l.chout)).collect();
        assert_eq!(dec, vec![(384, 192), (192, 96), (96, 48), (48, 16)]);
        let tdec: Vec<(usize, usize)> = arch.tdecoder.iter().map(|l| (l.chin, l.chout)).collect();
        assert_eq!(tdec, vec![(384, 192), (192, 96), (96, 48), (48, 8)]);

        assert_eq!(arch.bottleneck_freqs, 8);
        assert_eq!(arch.bottleneck_channels, 384);
        assert_eq!(arch.transformer_channels, 512);
        assert_eq!(arch.transformer_hidden, 2048);
        assert_eq!(arch.freq_emb_rows, 512);
        assert_eq!(arch.output_channels, 16);
    }

    #[test]
    fn cdx23_python_kwargs_build_a_valid_three_stem_config() {
        use crate::ckpt::pickle::Value;
        let entry = |k: &str, v: Value| (Value::Str(k.to_string()), v);
        let dict = Value::Dict(vec![
            entry("sources", Value::List(vec![
                Value::Str("music".into()),
                Value::Str("sfx".into()),
                Value::Str("speech".into()),
            ])),
            entry("audio_channels", Value::Int(2)),
            entry("samplerate", Value::Int(44100)),
            entry("segment", Value::Float(8.68)),
            entry("channels", Value::Int(48)),
            entry("growth", Value::Int(2)),
            entry("nfft", Value::Int(4096)),
            entry("depth", Value::Int(4)),
            entry("bottom_channels", Value::Int(0)),
            entry("dconv_mode", Value::Int(1)),
            entry("t_layers", Value::Int(5)),
            entry("t_heads", Value::Int(8)),
        ]);
        let config = HtdemucsConfig::from_python_kwargs(&dict).unwrap();
        assert_eq!(config.sources, vec!["music", "sfx", "speech"]);
        assert!((config.segment - 8.68).abs() < 1e-12);
        assert_eq!(config.dconv_mode, 1);
        assert_eq!(config.pre_transformer_channels(), 384);
        assert_eq!(config.transformer_channels(), 384);
        config.validate().unwrap();
        let arch = config.arch().unwrap();
        assert_eq!(arch.transformer_channels, 384);
        assert_eq!(arch.output_channels, 12);
        assert!(arch.encoder.iter().all(|l| l.dconv));
        assert!(arch.tencoder.iter().all(|l| l.dconv));
        assert!(arch.decoder.iter().all(|l| !l.dconv));
        assert!(arch.tdecoder.iter().all(|l| !l.dconv));
        assert!(HtdemucsConfig::default().arch().unwrap().decoder.iter().all(|l| l.dconv));
    }

    #[test]
    fn python_kwargs_and_validate_reject_invalid_values() {
        use crate::ckpt::pickle::Value;
        let dict = |k: &str, v: Value| Value::Dict(vec![(Value::Str(k.into()), v)]);
        assert!(HtdemucsConfig::from_python_kwargs(&dict("channels", Value::Float(48.9))).is_err());
        assert!(HtdemucsConfig::from_python_kwargs(&dict("freq_emb", Value::Float(f64::NAN))).is_err());
        assert!(HtdemucsConfig::from_python_kwargs(&dict("cac", Value::Int(2))).is_err());
        assert!(HtdemucsConfig::from_python_kwargs(&dict("sources", Value::List(vec![]))).is_err());
        assert!(HtdemucsConfig::from_python_kwargs(&dict("sources", Value::Str("vocals".into()))).is_err());
        assert!(HtdemucsConfig::from_python_kwargs(&dict("segment", Value::Opaque("fractions.Fraction".into()))).is_err());
        assert!(HtdemucsConfig::from_python_kwargs(&dict("segment", Value::Float(0.0))).is_err());
        assert!(HtdemucsConfig::from_python_kwargs(&dict("segment", Value::None)).is_ok());

        let mut cfg = HtdemucsConfig::default();
        cfg.depth = 0;
        assert!(cfg.validate().is_err());

        let mut cfg = HtdemucsConfig::default();
        cfg.t_heads = 3; // 512 is not divisible by 3
        assert!(cfg.validate().is_err());

        let mut cfg = HtdemucsConfig::default();
        cfg.sources = vec!["music".into(), "music".into(), "speech".into()];
        assert!(cfg.validate().is_err());
    }
}
