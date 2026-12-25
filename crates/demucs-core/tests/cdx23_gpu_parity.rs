//! GPU-vs-host parity and stem-selection checks for the CDX'23 cinematic 3-stem
//! checkpoint. Runs when `DEMUCS_CDX23_MODEL` points to a checkpoint file
//! (`.th` or `.safetensors`); skips cleanly when unset or missing.
use demucs_core::demucs::pipeline::SeparateOptions;
use demucs_core::{Backend, Demucs, LoadOptions, ModelVariant, StemId, StemSelection};

fn test_signal(samples: usize) -> (Vec<f32>, Vec<f32>) {
    let tau = std::f32::consts::TAU;
    let mut left = Vec::with_capacity(samples);
    let mut right = Vec::with_capacity(samples);
    for i in 0..samples {
        let t = i as f32 / 44100.0;
        let envelope = (t * 2.3).sin() * 0.5 + 0.5;
        left.push((t * 220.0 * tau).sin() * 0.08 * envelope + (t * 531.0 * tau).sin() * 0.03);
        right.push((t * 246.94 * tau).sin() * 0.07 * envelope + (t * 712.0 * tau).sin() * 0.02);
    }
    (left, right)
}

fn snr_db(a: &[f32], b: &[f32]) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (x, y) = (x as f64, y as f64);
        sig += x * x;
        let d = x - y;
        err += d * d;
    }
    10.0 * (sig / err.max(1e-20)).log10()
}

#[test]
fn cdx23_gpu_matches_cpu_and_honours_stem_selection() {
    let Some(path) = std::env::var_os("DEMUCS_CDX23_MODEL").map(std::path::PathBuf::from) else {
        eprintln!("skipping: set DEMUCS_CDX23_MODEL to run CDX'23 GPU parity");
        return;
    };
    if !path.is_file() {
        eprintln!("skipping: {} is not present", path.display());
        return;
    }

    assert_eq!(StemId::parse("speech"), Some(StemId::Speech));
    assert_eq!(ModelVariant::from_name("cdx23"), Some(ModelVariant::Cdx23));

    let wrong_stem = Demucs::load(
        &path,
        LoadOptions {
            variant: ModelVariant::Cdx23,
            stems: StemSelection::Some(vec![StemId::Vocals]),
        },
        Backend::Cpu,
    );
    match wrong_stem {
        Err(demucs_core::Error::Config(_)) => {}
        Err(e) => panic!("Vocals must be rejected with Error::Config on a CDX'23 model, got {e:?}"),
        Ok(_) => panic!("Vocals must be rejected with Error::Config on a CDX'23 model, got Ok"),
    }

    let all_opts = LoadOptions {
        variant: ModelVariant::Cdx23,
        stems: StemSelection::All,
    };
    let cpu = Demucs::load(&path, all_opts.clone(), Backend::Cpu).expect("cpu load");
    assert_eq!(cpu.variant(), ModelVariant::Cdx23);
    assert_eq!(
        cpu.sources(),
        &["music".to_string(), "sfx".to_string(), "speech".to_string()]
    );

    let gpu = match Demucs::load(&path, all_opts, Backend::Auto) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping GPU parity: {e}");
            return;
        }
    };
    eprintln!("cdx23 parity backend: {}", gpu.backend_tag());
    if !gpu.backend_tag().starts_with("wgpu") {
        eprintln!("skipping GPU parity: no wgpu runner");
        return;
    }

    // 3.6 s is shorter than one 8.68 s segment, exercising chunk padding and OLA.
    let samples = 158_760;
    let (left, right) = test_signal(samples);
    let options = SeparateOptions {
        shifts: 0,
        overlap: 0.25,
        transition_power: 1.0,
        segment: None,
    };
    let cpu_stems = cpu
        .separate_with_options(&left, &right, 44100, &options, &mut |_| {})
        .expect("cpu separate");
    let gpu_stems = gpu
        .separate_with_options(&left, &right, 44100, &options, &mut |_| {})
        .expect("gpu separate");
    assert_eq!(cpu_stems.len(), 3);
    assert_eq!(gpu_stems.len(), 3);
    for (c, g) in cpu_stems.iter().zip(gpu_stems.iter()) {
        assert_eq!(c.id, g.id);
        assert_eq!(g.left.len(), samples);
        assert_eq!(g.right.len(), samples);
        let snr_l = snr_db(&c.left, &g.left);
        let snr_r = snr_db(&c.right, &g.right);
        eprintln!("{} snr L={snr_l:.2} dB R={snr_r:.2} dB", g.id);
        assert!(snr_l > 40.0 && snr_r > 40.0, "{} SNR too low: {snr_l}, {snr_r}", g.id);
    }

    let speech_only = Demucs::load(
        &path,
        LoadOptions {
            variant: ModelVariant::Cdx23,
            stems: StemSelection::Some(vec![StemId::Speech]),
        },
        Backend::Cpu,
    )
    .expect("speech-only load");
    let subset = speech_only
        .separate_with_options(&left, &right, 44100, &options, &mut |_| {})
        .expect("subset separate");
    assert_eq!(subset.len(), 1);
    assert_eq!(subset[0].id, StemId::Speech);
    assert_eq!(subset[0].left, cpu_stems[2].left);
    assert_eq!(subset[0].right, cpu_stems[2].right);
}
