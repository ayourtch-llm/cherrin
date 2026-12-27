//! Needs the real weights: `cargo test --release -- --ignored`
#![cfg(any(target_os = "macos", target_os = "linux"))]

use cherrin::{
    container::Container,
    model::{Model, gpu::GpuModel},
};

/// Multiplies one token's worth of real matrices, covering every weight format, on both.
#[test]
#[ignore = "needs the model file and a GPU"]
fn gpu_matches_cpu() {
    let c = Container::open(&cherrin::models::find_neutrino()).unwrap();
    #[cfg(target_os = "macos")]
    cherrin::gpu::bench(&c).unwrap();
    #[cfg(target_os = "linux")]
    cherrin::cuda::bench(&c).unwrap();
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert!(a.iter().all(|x| x.is_finite()));
    let size = (b.iter().map(|x| x * x).sum::<f32>() / b.len() as f32).sqrt();
    a.iter().zip(b).map(|(a, b)| (a - b).abs() / size).fold(0.0, f32::max)
}

/// The hidden state after every layer run, and the logits. The GPU keeps keys and values in f16, so
/// results aren't identical.
#[test]
#[ignore = "needs the model file and a GPU"]
fn gpu_layers_match_cpu() {
    let c = Container::open(&cherrin::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let gpu = GpuModel::new(&c, &model).unwrap();
    // Spread over the vocabulary, plus special tokens.
    let mut tokens: Vec<u32> = (0..36).map(|i| (i * i * 7919 + 13) % 200_000).collect();
    tokens.extend([200_000, 200_004, 200_057]);
    let mut swaps = 0;
    for (t, token) in gpu.compare_with_cpu(&tokens).unwrap().iter().enumerate() {
        assert_eq!((token.layers.len(), token.expert_regrets.len()), (48, 48));
        for (run, (d, regret)) in token.layers.iter().zip(&token.expert_regrets).enumerate() {
            // Written so that NaN fails too.
            assert!(*d < 0.03, "token {t}, layer run {run}: {d}");
            // Rounding may flip near-ties. Neighbouring experts are typically 1e-2 apart.
            assert!(
                *regret < 1e-3,
                "token {t}, layer run {run}: picked an expert {regret} below the best"
            );
            swaps += usize::from(*regret > 0.0);
        }
        assert!(token.logits < 0.03, "token {t}, logits: {}", token.logits);
    }
    println!("{swaps} near-ties went the other way");
    assert!(swaps < 20, "too many different experts: {swaps}");
}

/// Past 1,024 tokens, sliding layers reuse the oldest cache entries.
#[test]
#[ignore = "needs the model file and a GPU"]
fn gpu_matches_cpu_past_the_window() {
    let c = Container::open(&cherrin::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let gpu = GpuModel::new(&c, &model).unwrap();
    let tokens: Vec<u32> = (0..1060).map(|i| (i * i * 7919 + 13) % 200_000).collect();
    let (mut on_cpu, mut on_gpu) = (model.session(), gpu.session(tokens.len()).unwrap());
    let mut want = None;
    for batch in tokens.chunks(64) {
        want = model.forward(&mut on_cpu, batch, true).unwrap();
    }
    let got = gpu.forward(&mut on_gpu, &tokens, true).unwrap().unwrap();
    let want = want.unwrap();
    // Looser than above: over this many choices, some experts are near-ties.
    let d = largest_difference(&got, &want);
    assert!(d < 0.1, "logits differ by {d}");
    let top = |x: &[f32]| (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b]));
    assert_eq!(top(&got), top(&want));
    assert!(gpu.forward(&mut on_gpu, &[1], true).is_err(), "the context is full");
}
