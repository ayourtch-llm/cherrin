//! End-to-end integration tests for `CHRENGR1` CPU-`mmap` Engram memory cartridges:
//! - Fast binary + library tests run automatically on every `cargo test` (no model or GPU needed).
//! - Full GPU CLI workflow test (`#[ignore]`) runs in `tools/check.sh`.

use std::{
    path::{Path, PathBuf},
    process::Command,
};

use cherrin::{
    container::Container,
    engram::{self, EngramBuilder, EngramConfig, EngramView},
    expert::HIDDEN,
};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cherrin-engram-itest-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_bin(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_cherrin"))
        .args(args)
        .output()
        .expect("failed to execute cherrin binary")
}

#[test]
fn cli_engram_inspect_and_rejects_bad_files() {
    let dir = temp_dir("inspect");
    let eng_path = dir.join("demo.engram");
    let bogus_path = dir.join("bogus.engram");

    let mut b = EngramBuilder::new(EngramConfig {
        inject_run: 42,
        ngram_min: 2,
        ngram_max: 4,
        buckets: 64,
        gate_temp: 12.0,
        gate_bias: -6.0,
    })
    .unwrap();
    let key = vec![0.5f32; HIDDEN];
    let val = vec![-0.25f32; HIDDEN];
    b.insert(&[10, 20], &key, &val).unwrap();
    b.insert(&[10, 20, 30], &key, &val).unwrap();
    b.write(&eng_path).unwrap();

    let out = run_bin(&["engram", "inspect", eng_path.to_str().unwrap()]);
    assert!(
        out.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("inject_run=42") && stdout.contains("slots=2/64"),
        "unexpected engram inspect stdout: {stdout}"
    );

    // Reject bad magic file.
    std::fs::write(&bogus_path, b"BADMAGIC0123456789abcdef").unwrap();
    let bad = run_bin(&["engram", "inspect", bogus_path.to_str().unwrap()]);
    assert!(!bad.status.success(), "inspect should reject bad magic");

    // Verify mmap view opens cleanly and fingerprint changes with scale.
    let c = Container::open(&eng_path).unwrap();
    let v1 = EngramView::from_container(&c, 1.0).unwrap();
    let v2 = EngramView::from_container(&c, 0.5).unwrap();
    assert_eq!(v1.populated_slots(), 2);
    assert_ne!(v1.fingerprint, v2.fingerprint);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn engram_jsonl_parser_validates_entries() {
    let ok = engram::parse_build_jsonl("# comment line\n\n{\"fact\":\"Port is 47192\",\"prompt\":\"The port is\"}\n")
        .unwrap();
    assert_eq!(ok.len(), 1);
    assert_eq!(ok[0].tail_tokens, 4);
    assert!(engram::parse_build_jsonl("").is_err());
    assert!(engram::parse_build_jsonl("{\"fact\":\"\",\"prompt\":\"x\"}").is_err());

    // Shared-context fallback + `query` alias + `response` continuation.
    let ctx_ok =
        engram::parse_build_jsonl_with_context("{\"query\":\"Port?\",\"response\":\" 47192\"}\n", Some("Shared doc"))
            .unwrap();
    assert_eq!(ctx_ok[0].fact, "Shared doc");
    assert_eq!(ctx_ok[0].prompt, "Port?");
    assert_eq!(ctx_ok[0].response, " 47192");
}

#[test]
fn cli_engram_sleep_consolidates_and_compacts_cartridge() {
    let dir = temp_dir("sleep");
    let raw_path = dir.join("raw.engram");
    let sleep_path = dir.join("consolidated.engram");

    let mut b = EngramBuilder::new(EngramConfig {
        inject_run: 48,
        ngram_min: 2,
        ngram_max: 3,
        buckets: 256,
        gate_temp: 12.0,
        gate_bias: -6.0,
    })
    .unwrap();
    let k = vec![0.2f32; HIDDEN];
    let v_good = vec![0.1f32; HIDDEN]; // ||v|| = 4.8
    let v_dead = vec![1e-4f32; HIDDEN]; // ||v|| = 0.0048 < 0.5 -> pruned
    let v_huge = vec![2.0f32; HIDDEN]; // ||v|| = 96.0 > 30.0 -> clipped
    b.insert(&[1, 2], &k, &v_good).unwrap();
    b.insert(&[3, 4], &k, &v_dead).unwrap();
    b.insert(&[5, 6], &k, &v_huge).unwrap();
    b.write(&raw_path).unwrap();

    let out = run_bin(&[
        "engram",
        "sleep",
        raw_path.to_str().unwrap(),
        "-o",
        sleep_path.to_str().unwrap(),
        "--min-norm",
        "0.5",
        "--max-norm",
        "30.0",
    ]);
    assert!(
        out.status.success(),
        "engram sleep failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rep = engram::inspect(&sleep_path).unwrap();
    assert_eq!(rep.populated, 2);
    assert_eq!(rep.config.buckets, 16);
    assert!(rep.mean_value_norm <= 20.0);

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

/// Full end-to-end GPU CLI test for forward-only one-shot Engram compilation:
/// `engram build` -> `engram inspect` -> `--engram score` on target query (improves loss with zero
/// backprop!) AND `--engram score` on an unrelated document (exact zero pollution!).
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
#[ignore = "needs the model file and a GPU"]
fn cli_engram_build_inspect_and_recall_end_to_end() {
    let dir = temp_dir("gpu-e2e");
    let model_path = cherrin::models::find_neutrino();
    let tok_path = cherrin::models::resolve_tokenizer(None, &model_path, Path::new("models"));
    let facts_path = dir.join("facts.jsonl");
    let eng_path = dir.join("hyperion.engram");
    let query_path = dir.join("query.txt");
    let unrelated_path = dir.join("unrelated.txt");

    std::fs::write(
        &facts_path,
        "{\"fact\":\"The Cherrin Hyperion Protocol uses port 47192 and opcode 0xA4.\",\"prompt\":\"The Cherrin Hyperion Protocol uses port 47192\",\"tail_tokens\":8}\n",
    )
    .unwrap();
    std::fs::write(&query_path, "The Cherrin Hyperion Protocol uses port 47192").unwrap();
    std::fs::write(
        &unrelated_path,
        "The quick brown fox jumps over the lazy dog near the river.",
    )
    .unwrap();

    let model_str = model_path.to_str().unwrap();
    let tok_str = tok_path.to_str().unwrap();
    let facts_str = facts_path.to_str().unwrap();
    let eng_str = eng_path.to_str().unwrap();
    let query_str = query_path.to_str().unwrap();
    let unrelated_str = unrelated_path.to_str().unwrap();

    // 1. One-shot forward-only build (no backprop, default inject_run=48 post-L23).
    let build = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "engram",
        "build",
        "--data",
        facts_str,
        "-o",
        eng_str,
        "--buckets",
        "64",
    ]);
    assert!(
        build.status.success(),
        "engram build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );

    // 2. Inspect built cartridge.
    let rep = engram::inspect(&eng_path).unwrap();
    assert!(rep.populated > 0 && rep.mean_value_norm > 0.0);

    // 3. Score target query WITHOUT the fact in context: engram must lower cross-entropy loss!
    let base_q = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "score",
        query_str,
        "0",
        "64",
    ]);
    assert!(base_q.status.success());
    let base_q_loss = parse_mean_score(&String::from_utf8_lossy(&base_q.stdout));

    let eng_q = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "--engram",
        eng_str,
        "score",
        query_str,
        "0",
        "64",
    ]);
    assert!(
        eng_q.status.success(),
        "engram score failed: {}",
        String::from_utf8_lossy(&eng_q.stderr)
    );
    let eng_q_loss = parse_mean_score(&String::from_utf8_lossy(&eng_q.stdout));
    println!("One-shot Engram query loss: {base_q_loss:.3} -> {eng_q_loss:.3}");
    assert!(
        eng_q_loss < base_q_loss,
        "one-shot Engram did not improve recall loss ({base_q_loss:.3} -> {eng_q_loss:.3})"
    );

    // 4. Score unrelated text: exact zero pollution!
    let base_u = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "score",
        unrelated_str,
        "0",
        "64",
    ]);
    let eng_u = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "--engram",
        eng_str,
        "score",
        unrelated_str,
        "0",
        "64",
    ]);
    assert_eq!(
        parse_mean_score(&String::from_utf8_lossy(&base_u.stdout)),
        parse_mean_score(&String::from_utf8_lossy(&eng_u.stdout)),
        "unrelated text was perturbed by Engram cartridge"
    );

    // 5. Greedy generation WITHOUT the fact in context must recall exact 5-digit port `47192`!
    let base_gen = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "generate",
        "The Cherrin Hyperion Protocol uses port",
        "8",
    ]);
    assert!(base_gen.status.success());
    let base_text = String::from_utf8_lossy(&base_gen.stdout);
    assert!(
        !base_text.contains("47192"),
        "base model unexpectedly already generated 47192: {base_text}"
    );

    let eng_gen = run_bin(&[
        "--no-auto",
        "--model",
        model_str,
        "--tokenizer",
        tok_str,
        "--engram",
        eng_str,
        "generate",
        "The Cherrin Hyperion Protocol uses port",
        "8",
    ]);
    assert!(
        eng_gen.status.success(),
        "engram generate failed: {}",
        String::from_utf8_lossy(&eng_gen.stderr)
    );
    let eng_text = String::from_utf8_lossy(&eng_gen.stdout);
    println!("Base gen:   {}", base_text.trim());
    println!("Engram gen: {}", eng_text.trim());
    assert!(
        eng_text.contains("47192"),
        "one-shot Engram did not recall 47192 verbatim: {eng_text}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
