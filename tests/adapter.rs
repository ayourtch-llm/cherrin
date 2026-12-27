//! End-to-end integration tests for `CHRLORA1` LoRA cartridges:
//! - Fast binary + library tests run automatically on every `cargo test` (no model or GPU needed).
//! - Full GPU CLI workflow test (`#[ignore]`) runs in `tools/check.sh`.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Command,
};

use cherrin::adapter::{self, Cartridge, LoRaPair, SplitMix64, Target};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cherrin-itest-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_cartridge(layers: &[usize], rank: usize, alpha: f32, seed: u64) -> Cartridge {
    let mut rng = SplitMix64::new(seed);
    let mut targets = BTreeMap::new();
    for &layer in layers {
        for target in [Target::Q, Target::O] {
            let (rows, cols) = (target.rows(), target.cols());
            let a = (0..rows * rank).map(|_| rng.next_normal() * 0.04).collect();
            let b = (0..rank * cols).map(|_| rng.next_normal() * 0.04).collect();
            targets.insert((layer, target), LoRaPair { a, b, rank });
        }
    }
    Cartridge { rank, alpha, targets }
}

fn run_bin(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_cherrin"))
        .args(args)
        .output()
        .expect("failed to execute cherrin binary")
}

#[test]
fn cli_adapter_inspect_and_compose_round_trip() {
    let dir = temp_dir("inspect-compose");
    let a_path = dir.join("a.weights");
    let b_path = dir.join("b.weights");
    let ab_path = dir.join("ab.weights");
    let zero_path = dir.join("zero.weights");

    make_cartridge(&[6, 23], 4, 8.0, 11).write(&a_path).unwrap();
    make_cartridge(&[6, 23], 6, 6.0, 29).write(&b_path).unwrap();

    // 1. Inspect A via the real CLI binary (no model file required).
    let out = run_bin(&["adapter", "inspect", a_path.to_str().unwrap()]);
    assert!(
        out.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("rank=4, alpha=8"),
        "unexpected inspect stdout: {stdout}"
    );
    assert!(
        stdout.contains("L06") && stdout.contains("L23"),
        "missing layers: {stdout}"
    );

    // 2. Compose A:0.75 + B:-0.5 and SVD-compress from rank 10 -> rank 6.
    let spec_a = format!("{}:0.75", a_path.display());
    let spec_b = format!("{}:-0.5", b_path.display());
    let out = run_bin(&[
        "adapter",
        "compose",
        "-o",
        ab_path.to_str().unwrap(),
        "--rank",
        "6",
        &spec_a,
        &spec_b,
    ]);
    assert!(
        out.status.success(),
        "compose failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("max rank 10 -> 6") && stdout.contains("retained energy"),
        "unexpected compose stdout: {stdout}"
    );
    let rep = adapter::inspect(&ab_path).unwrap();
    assert_eq!(rep.rank, 6);
    assert_eq!(rep.targets.len(), 4);
    assert!(rep.targets.iter().all(|t| t.norm_delta > 0.0));

    // 3. Exact self-cancellation: A:1.0 + A:-1.0 -> near-zero Frobenius norm.
    let spec_pos = format!("{}:1.0", a_path.display());
    let spec_neg = format!("{}:-1.0", a_path.display());
    let out = run_bin(&[
        "adapter",
        "compose",
        "-o",
        zero_path.to_str().unwrap(),
        "--rank",
        "4",
        &spec_pos,
        &spec_neg,
    ]);
    assert!(
        out.status.success(),
        "cancel compose failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let zero_rep = adapter::inspect(&zero_path).unwrap();
    for t in &zero_rep.targets {
        assert!(
            t.norm_delta < 1e-4,
            "L{:02}.{} did not cancel: ||s*A*B||_F = {}",
            t.layer,
            t.target.name(),
            t.norm_delta
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_adapter_compose_rejects_bad_inputs() {
    let dir = temp_dir("bad-inputs");
    let bogus = dir.join("not_a_lora.weights");
    let valid = dir.join("valid.weights");
    let out_file = dir.join("out.weights");
    std::fs::write(&bogus, b"NOTMAGIC0123456789abcdef").unwrap();
    make_cartridge(&[23], 4, 4.0, 5).write(&valid).unwrap();

    // Bad magic file refused by inspect.
    let res = run_bin(&["adapter", "inspect", bogus.to_str().unwrap()]);
    assert!(!res.status.success(), "inspect should reject bad magic");

    // Non-numeric scale refused by compose.
    let bad_scale = format!("{}:nope", valid.display());
    let res = run_bin(&["adapter", "compose", "-o", out_file.to_str().unwrap(), &bad_scale]);
    assert!(!res.status.success(), "compose should reject bad scale");

    // Zero rank refused by compose.
    let res = run_bin(&[
        "adapter",
        "compose",
        "-o",
        out_file.to_str().unwrap(),
        "--rank",
        "0",
        valid.to_str().unwrap(),
    ]);
    assert!(!res.status.success(), "compose should reject --rank 0");

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn parse_mean_score(stdout: &str) -> f64 {
    for line in stdout.lines().rev() {
        if let Some(rest) = line.strip_prefix("mean ")
            && let Some(num) = rest.split_whitespace().next()
        {
            return num.parse().expect("valid mean loss float");
        }
    }
    panic!("could not find `mean <float>` in score output:\n{stdout}");
}

/// Full end-to-end context-to-LoRA ("Sleep") distillation test on a real GPU:
/// distills an in-context fictional protocol spec into a `CHRLORA1` LoRA cartridge via
/// closed-form Woodbury ridge-SVD while anchoring general-text replay KL, then verifies:
/// 1. Context-free `generate` recalls `"58319 with cipher VEX-42"` verbatim (base guesses `80`/`443`),
/// 2. Context-free bare loss drops dramatically (> 2 nats),
/// 3. Unrelated replay text stays tightly anchored, and
/// 4. Exact `adapter compose` cancellation (`A:1.0 + A:-1.0`) restores the base score.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
#[ignore = "needs the model file and a GPU"]
fn cli_adapter_distill_transfers_context_and_preserves_replay() {
    let dir = temp_dir("gpu-distill-e2e");
    let model_path = cherrin::models::find_neutrino();
    let tok_path = cherrin::models::resolve_tokenizer(None, &model_path, Path::new("models"));
    let jsonl_path = dir.join("sleep.jsonl");
    let bare_path = dir.join("bare.txt");
    let replay_path = dir.join("replay.txt");
    let out_path = dir.join("sleep.lora");
    let zero_path = dir.join("zero.lora");

    let query = "The Solara Relay listens on port";
    let response = " 58319 with cipher VEX-42.";
    let context = "Internal Operations Manual: The Solara Relay listens on port 58319 with cipher VEX-42.\n\n";
    std::fs::write(
        &jsonl_path,
        format!(
            "{}\n",
            serde_json::json!({
                "context": context,
                "query": query,
                "response": response,
            })
        ),
    )
    .unwrap();
    std::fs::write(&bare_path, format!("{query}{response}")).unwrap();
    std::fs::write(
        &replay_path,
        "The sky appears blue during the day because short-wavelength light scatters more strongly in the atmosphere.",
    )
    .unwrap();

    let model_str = model_path.to_str().unwrap();
    let tok_str = tok_path.to_str().unwrap();
    let jsonl_str = jsonl_path.to_str().unwrap();
    let bare_str = bare_path.to_str().unwrap();
    let replay_str = replay_path.to_str().unwrap();
    let out_str = out_path.to_str().unwrap();
    let zero_str = zero_path.to_str().unwrap();

    // 1. Bare (context-free) base scores and base generation (must not know the secret port).
    let base_bare = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "score",
        bare_str,
        "0",
        "64",
    ]);
    assert!(
        base_bare.status.success(),
        "base bare score failed: {}",
        String::from_utf8_lossy(&base_bare.stderr)
    );
    let base_bare_loss = parse_mean_score(&String::from_utf8_lossy(&base_bare.stdout));

    let base_rep = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "score",
        replay_str,
        "0",
        "64",
    ]);
    assert!(base_rep.status.success());
    let base_rep_loss = parse_mean_score(&String::from_utf8_lossy(&base_rep.stdout));

    let base_gen = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "generate",
        query,
        "16",
    ]);
    assert!(base_gen.status.success());
    let base_gen_out = String::from_utf8_lossy(&base_gen.stdout);
    assert!(
        !base_gen_out.contains("58319"),
        "base model unexpectedly knew fictional port 58319:\n{base_gen_out}"
    );

    // 2. Run on-device closed-form Context-to-LoRA distillation with replay anchor (~3 s on M1 Pro).
    let distill = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "adapter",
        "distill",
        "--data",
        jsonl_str,
        "--replay",
        replay_str,
        "--replay-weight",
        "1.0",
        "-o",
        out_str,
        "--rank",
        "8",
        "--layers",
        "20..24",
        "--ridge",
        "1e-2",
    ]);
    let distill_stdout = String::from_utf8_lossy(&distill.stdout);
    let distill_stderr = String::from_utf8_lossy(&distill.stderr);
    assert!(
        distill.status.success(),
        "adapter distill failed:\nstdout:\n{distill_stdout}\nstderr:\n{distill_stderr}"
    );
    assert!(
        distill_stdout.contains("distill KL") && distill_stdout.contains("replay KL 0.0000 ->"),
        "expected exact 0.0000 initial replay KL in distill stdout:\n{distill_stdout}"
    );

    // 3. Inspect cartridge and verify verbatim context-free recall + tight replay anchoring.
    let rep = adapter::inspect(&out_path).unwrap();
    assert_eq!(rep.rank, 8);
    assert_eq!(rep.targets.len(), 4);

    let adapted_gen = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "--adapter",
        out_str,
        "generate",
        query,
        "16",
    ]);
    assert!(
        adapted_gen.status.success(),
        "adapted generate failed: {}",
        String::from_utf8_lossy(&adapted_gen.stderr)
    );
    let adapted_gen_out = String::from_utf8_lossy(&adapted_gen.stdout);
    assert!(
        adapted_gen_out.contains("58319") && adapted_gen_out.contains("VEX-42"),
        "distilled LoRA failed verbatim recall without context:\n{adapted_gen_out}"
    );

    let adapted_bare = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "--adapter",
        out_str,
        "score",
        bare_str,
        "0",
        "64",
    ]);
    assert!(adapted_bare.status.success());
    let adapted_bare_loss = parse_mean_score(&String::from_utf8_lossy(&adapted_bare.stdout));

    let adapted_rep = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "--adapter",
        out_str,
        "score",
        replay_str,
        "0",
        "64",
    ]);
    assert!(adapted_rep.status.success());
    let adapted_rep_loss = parse_mean_score(&String::from_utf8_lossy(&adapted_rep.stdout));

    eprintln!(
        "distill E2E: bare loss {base_bare_loss:.4} -> {adapted_bare_loss:.4} | replay loss {base_rep_loss:.4} -> {adapted_rep_loss:.4}\ngen: {adapted_gen_out}\n{distill_stdout}"
    );
    assert!(
        adapted_bare_loss < base_bare_loss - 2.0,
        "distilled adapter did not drop bare loss by >2 nats: {base_bare_loss:.4} -> {adapted_bare_loss:.4}"
    );
    assert!(
        (adapted_rep_loss - base_rep_loss).abs() < 0.05,
        "replay-anchored adapter drifted too far on unrelated text: {base_rep_loss:.4} -> {adapted_rep_loss:.4}"
    );

    // 4. Exact cancellation via compose (`A:1.0 + A:-1.0`) restores base score.
    let pos = format!("{out_str}:1.0");
    let neg = format!("{out_str}:-1.0");
    let cancel = run_bin(&["adapter", "compose", "-o", zero_str, "--rank", "8", &pos, &neg]);
    assert!(
        cancel.status.success(),
        "cancel compose failed: {}",
        String::from_utf8_lossy(&cancel.stderr)
    );
    let restored = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "--adapter",
        zero_str,
        "score",
        bare_str,
        "0",
        "64",
    ]);
    assert!(restored.status.success());
    let restored_loss = parse_mean_score(&String::from_utf8_lossy(&restored.stdout));
    assert!(
        (restored_loss - base_bare_loss).abs() <= 0.002,
        "cancelled adapter did not restore base score: {restored_loss:.4} vs {base_bare_loss:.4}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
