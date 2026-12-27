//! Replays recorded tokens at temperature 0, against the base model and against an earlier build of
//! this engine: `cargo test --release --test golden -- --ignored --test-threads=1`
//!
//! After an intended change to the results, look at the differences it reports, then record new ones
//! with `CHERRIN_BLESS=1`.
#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::{collections::BTreeMap, path::Path};

use cherrin::{
    container::Container,
    model::{
        Model,
        gpu::{GpuModel, KvFormat},
    },
    reference::Reference,
};
use serde::{Deserialize, Serialize};

/// Best tokens to record for each step.
const TOP: usize = 5;
/// Allowed average difference in the recorded logits. The same kind of GPU should give the same ones.
const TOLERANCE: f64 = 0.05;
/// Others round differently, which flips near-ties between experts. An M4 Pro differs from an M1 Pro
/// by up to 0.17, which is as much as 8 bits differ from 16. So this only finds larger mistakes.
const OTHER_GPU_TOLERANCE: f64 = 0.3;
/// Whose recordings to use if there are none from this kind of GPU.
const DEFAULT_GPU: &str = "apple-m1-pro";
/// Each reference, the fewest steps out of 125 that must agree with it, and the largest divergence.
const REFERENCES: [(&str, usize, f64); 3] = [("short", 101, 0.16), ("long", 114, 0.07), ("code", 104, 0.145)];

/// The best tokens and their logits, by step.
type Steps = Vec<Vec<(u32, f32)>>;

#[derive(Deserialize, Serialize)]
struct Golden {
    /// The weights these are from. Others would give different results without anything being wrong.
    model: String,
    /// After each token of the references.
    replays: BTreeMap<String, Steps>,
    /// Our own reply to the short prompt, one token at a time.
    reply: Vec<u32>,
    reply_steps: Steps,
}

fn best(logits: &[f32]) -> Vec<(u32, f32)> {
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    let by_logit = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
    order.select_nth_unstable_by(TOP, by_logit);
    order.truncate(TOP);
    order.sort_by(by_logit);
    order.into_iter().map(|t| (t, logits[t as usize])).collect()
}

/// False for NaN too.
fn within(x: f64, limit: f64) -> bool {
    x <= limit
}

/// Average difference between the recorded logits and ours for the same tokens.
fn drift(name: &str, golden: &Steps, logits: &[Vec<f32>]) -> f64 {
    assert_eq!(golden.len(), logits.len(), "{name}: different number of steps");
    let mut differences = Vec::new();
    let mut flips = 0;
    for (golden, logits) in golden.iter().zip(logits) {
        flips += usize::from(best(logits)[0].0 != golden[0].0);
        differences.extend(golden.iter().map(|&(t, l)| f64::from((logits[t as usize] - l).abs())));
    }
    let mean = differences.iter().sum::<f64>() / differences.len() as f64;
    let worst = differences.iter().copied().fold(0.0, f64::max);
    println!("{name}: logits moved by {mean:.4} on average, {worst:.3} at most; {flips} best tokens changed");
    mean
}

#[test]
#[ignore = "needs the model file and a GPU"]
fn replies_match_recordings_with_16_bits() {
    check(KvFormat::Bits16);
}

#[test]
#[ignore = "needs the model file and a GPU"]
fn replies_match_recordings_with_8_bits() {
    check(KvFormat::Bits8);
}

fn check(format: KvFormat) {
    let c = Container::open(&cherrin::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let mut gpu = GpuModel::new(&c, &model).unwrap();
    gpu.kv_format = format;
    let mut problems = Vec::new();

    let mut replays = BTreeMap::new();
    for (name, fewest, most) in REFERENCES {
        let reference = Reference::open(Path::new(&format!("tests/reference/{name}.json"))).unwrap();
        let (prompt, inputs) = reference.inputs();
        let mut session = gpu.session(prompt.len() + inputs.len()).unwrap();
        gpu.forward(&mut session, prompt, false).unwrap();
        let logits = gpu.forward_all(&mut session, &inputs).unwrap();
        let a = reference.compare(&logits).unwrap();
        println!(
            "{name}: {} of {} agree with the base model, KL {:.4}",
            a.same, a.steps, a.divergence
        );
        if a.same < fewest || !within(a.divergence, most) {
            problems.push(format!("{name}: further from the base model than before"));
        }
        replays.insert(name.to_owned(), logits);
    }

    let short = Reference::open("tests/reference/short.json".as_ref()).unwrap();
    let path = |gpu: &str| format!("tests/golden/{gpu}-{}-bit.json", format.bits());
    let own = path(&gpu.gpu_name().to_lowercase().replace(' ', "-"));
    let bless = std::env::var("CHERRIN_BLESS").is_ok_and(|v| v == "1");
    let mut limit = TOLERANCE;
    let golden: Option<Golden> = (!bless).then(|| {
        let source = if Path::new(&own).exists() {
            own.clone()
        } else {
            println!("no recording from this kind of GPU, so allowing larger differences");
            limit = OTHER_GPU_TOLERANCE;
            path(DEFAULT_GPU)
        };
        let text = std::fs::read_to_string(source).unwrap();
        serde_json::from_str(&text).unwrap()
    });
    // Follow the recorded reply, so that one different token doesn't change all later ones.
    let mut session = gpu.session(short.prompt.len() + 64).unwrap();
    let mut logits = gpu.forward(&mut session, &short.prompt, true).unwrap().unwrap();
    let (mut reply, mut reply_logits) = (Vec::new(), Vec::new());
    for i in 0..64 {
        let token = golden.as_ref().map_or_else(|| best(&logits)[0].0, |g| g.reply[i]);
        reply.push(token);
        reply_logits.push(logits);
        logits = gpu.forward(&mut session, &[token], true).unwrap().unwrap();
    }

    let id = format!("{:016x}", gpu.fingerprint());
    if let Some(golden) = golden {
        assert_eq!(golden.model, id, "the recordings are from different weights");
        for (name, logits) in &replays {
            if !within(drift(name, &golden.replays[name], logits), limit) {
                problems.push(format!("{name}: logits differ from the recording"));
            }
        }
        if !within(drift("reply", &golden.reply_steps, &reply_logits), limit) {
            problems.push("reply: logits differ from the recording".to_owned());
        }
    } else {
        let steps = |logits: &Vec<Vec<f32>>| logits.iter().map(|l| best(l)).collect();
        let golden = Golden {
            model: id,
            replays: replays
                .iter()
                .map(|(name, logits)| (name.clone(), steps(logits)))
                .collect(),
            reply_steps: steps(&reply_logits),
            reply,
        };
        std::fs::create_dir_all("tests/golden").unwrap();
        std::fs::write(&own, serde_json::to_string(&golden).unwrap()).unwrap();
        println!("recorded {own}");
    }
    assert!(problems.is_empty(), "{problems:#?}");
}
