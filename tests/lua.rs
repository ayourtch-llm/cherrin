//! Integration tests for the inline zero-reset sandboxed Lua 5.4 coprocessor (`--lua`).
//! - Always-on sandbox + streaming interceptor tests run on every `cargo test` (no model or GPU needed).
//! - Live GPU CLI test (`#[ignore]`) runs in `tools/check.sh`.

#![cfg(feature = "lua")]

use std::{path::Path, process::Command, sync::Arc};

use cherrin::lua_vm::{LuaRuntime, LuaSandbox, MAX_CALLS_PER_REPLY};
use tokenizers::Tokenizer;

#[test]
fn lua_sandbox_persistent_algorithms_and_error_recovery() {
    let mut vm = LuaSandbox::new().unwrap();

    // Sieve of Eratosthenes defined in block 1, queried across blocks 2 & 3.
    let def = vm.eval(
        "function count_primes(n)
            local is_p = {}
            for i = 2, n do is_p[i] = true end
            for i = 2, math.floor(math.sqrt(n)) do
                if is_p[i] then
                    for j = i * i, n, i do is_p[j] = false end
                end
            end
            local c = 0
            for i = 2, n do if is_p[i] then c = c + 1 end end
            return c
        end",
    );
    assert_eq!(def, "ok");
    assert_eq!(vm.eval("count_primes(100)"), "25");
    assert_eq!(vm.eval("count_primes(1000)"), "168");

    // Syntax error returns clean `error:` and leaves previously defined functions intact.
    let syn = vm.eval("function broken(");
    assert!(syn.starts_with("error:"), "expected syntax error: {syn}");
    assert_eq!(vm.eval("count_primes(10)"), "4");

    // Infinite loop hits instruction fuel limit; VM stays healthy afterwards.
    let fuel = vm.eval("while true do end");
    assert!(fuel.contains("instruction limit"), "expected fuel limit: {fuel}");
    assert_eq!(vm.eval("6 * 7"), "42");

    // Blocked stdlibs & loaders are absent.
    assert_eq!(
        vm.eval("io == nil and os == nil and package == nil and debug == nil and load == nil and dofile == nil"),
        "true"
    );
}

#[test]
fn lua_interceptor_streams_multiple_blocks_and_caps_calls() {
    let tok = Arc::new(Tokenizer::from_file(cherrin::models::find_tokenizer()).unwrap());
    let rt = LuaRuntime::new(Arc::clone(&tok));
    let mut ic = rt.interceptor();

    let stream = "Thinking... <|lua|>x = 123456<|/lua|> next <|lua|>x * 789<|/lua|> done.";
    let ids = tok.encode(stream, false).unwrap().get_ids().to_vec();
    let mut results = Vec::new();
    for id in ids {
        if let Some(res_ids) = ic.push(id).unwrap() {
            results.push(tok.decode(&res_ids, true).unwrap());
        }
    }
    assert_eq!(
        results,
        vec!["<|result|>ok<|/result|>", "<|result|>97406784<|/result|>"]
    );
    assert_eq!(ic.total_calls, 2);

    // Verify hard call cap per reply.
    let mut ic2 = rt.interceptor();
    let block = tok.encode("<|lua|>1+1<|/lua|>", false).unwrap().get_ids().to_vec();
    let mut fired = 0usize;
    for _ in 0..(MAX_CALLS_PER_REPLY + 5) {
        for &id in &block {
            if ic2.push(id).unwrap().is_some() {
                fired += 1;
            }
        }
    }
    assert_eq!(fired, MAX_CALLS_PER_REPLY);
}

/// Real GPU end-to-end test: ask the model with `--lua` to compute `987654321 * 123456789`
/// using `<|lua|>...<|/lua|>`, verifying inline zero-reset `<|result|>121932631112635269<|/result|>`
/// injection and exact 18-digit product in the output.
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[test]
#[ignore = "needs the model file and a GPU"]
fn cli_lua_inline_multiplication_end_to_end() {
    let model_path = cherrin::models::find_neutrino();
    let tok_path = cherrin::models::resolve_tokenizer(None, &model_path, Path::new("models"));
    let out = Command::new(env!("CARGO_BIN_EXE_cherrin"))
        .args([
            "--no-auto",
            "--model",
            model_path.to_str().unwrap(),
            "--tokenizer",
            tok_path.to_str().unwrap(),
            "--lua",
            "chat",
            "--effort",
            "low",
            "Use `<|lua|>return 987654321 * 123456789<|/lua|>` to compute the exact product of 987654321 and 123456789, then state the exact number.",
            "384",
        ])
        .output()
        .expect("failed to execute cherrin binary");
    assert!(
        out.status.success(),
        "cherrin --lua chat failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    println!("{stdout}");
    assert!(
        stdout.contains("<|result|>121932631112635269<|/result|>"),
        "expected inline Lua result tag in output:\n{stdout}"
    );
    assert!(
        stdout.contains("121932631112635269"),
        "expected exact 18-digit product in output:\n{stdout}"
    );
}
