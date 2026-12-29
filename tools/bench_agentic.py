#!/usr/bin/env python3
"""Reproducible, cheat-proof long-context and agentic coding benchmark for Cherrin.

Runs two end-to-end suites using the compiled `cherrin` release binary under
identical greedy settings (temperature=0, seed=0, configurable --kv-bits and --draft):

  Part A — 64K / 128K / 206K Long-Context Parallel Tool Calling (`cherrin serve`)
    Generates a deterministic post-cutoff technical-specification corpus locally
    (zero downloads, zero pretraining contamination) or reads an external
    `--corpus` + `--spec` pair, then grades valid parallel OpenAI tool calls and
    multi-needle recall at 10% / 50% / 90% context depth.

  Part B — Cheat-Proof Multi-Task Agentic Coding (`cherrin agent`)
    Five original, non-public multi-file coding benchmarks spanning Rust and Python:
      1. `cherrin-bugfix`    — Cross-file bugfix in this Cherrin Rust crate
      2. `rust-ringlog`      — 3-file framed binary WAL (CRC, torn-tail recovery, compaction)
      3. `rust-mini-expr`    — Greenfield Rust recursive-descent expression engine + stdin CLI
      4. `py-dag-scheduler`  — 3-file Python DAG scheduler (cycle detection, tie-breaking, retries, dry-run)
      5. `py-config-cascade` — 4-file Python hierarchical INI parser/merger/interpolator + CLI

    Every task runs inside a fresh single-commit git snapshot (no prior git
    history) and is graded AFTER the agent exits using hidden post-run tests
    (or untouched `#[cfg(test)]` enforcement for `cherrin-bugfix`) so agents
    cannot inspect git history or weaken test assertions.

Quick start:
    # Verify all 5 task harnesses & graders offline (no GPU or weights needed):
    python3 tools/bench_agentic.py --selftest

    # Run the full suite mechanically on one or more models:
    python3 tools/bench_agentic.py --models cherrin-a1 neutrino-2 --json-out bench.json

    # Run only the 5 agentic coding tasks with explicit weight paths:
    python3 tools/bench_agentic.py --part b --models a2p1=/path/to/cherrin-a2-p1.weights
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

KNOWN_WEIGHT_RELS = {
    "cherrin-a1": ("models/cherrin-a1/cherrin-a1.weights", "model/cherrin-a1.weights"),
    "cherrin-a2": ("models/cherrin-a2/cherrin-a2.weights", "model/cherrin-a2.weights"),
    "cherrin-a2-p1": ("models/cherrin-a2-p1/cherrin-a2-p1.weights", "model/cherrin-a2-p1.weights"),
    "cherrin-big": ("models/cherrin-big/cherrin-big.weights", "model/cherrin-big.weights"),
    "neutrino-2": ("models/neutrino-2/neutrino-2-mac.weights", "model/neutrino-2-mac.weights"),
    "majorana-1": ("models/majorana-1/Majorana-1.gguf", "model/Majorana-1.gguf"),
    "majorana-1-1.5bpw": ("models/majorana-1-1.5bpw/Majorana-1-1.5bpw.gguf", "model/Majorana-1-1.5bpw.gguf"),
}

ALL_TASKS = (
    "cherrin-bugfix",
    "rust-ringlog",
    "rust-mini-expr",
    "py-dag-scheduler",
    "py-config-cascade",
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "record_spec_fact",
            "description": "Record a verified technical fact extracted from a specification document.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "description": "Exact document identifier"},
                    "author": {"type": "string", "description": "Primary author name"},
                    "key_spec": {
                        "type": "string",
                        "description": "Core protocol, operation, port/field, or algorithm specified",
                    },
                },
                "required": ["doc_id", "author", "key_spec"],
            },
        },
    }
]


def default_binary() -> str:
    return str(REPO_ROOT / "target" / "release" / "cherrin")


def default_tokenizer() -> str:
    for rel in ("models/tokenizer.json", "model/tokenizer.json"):
        p = REPO_ROOT / rel
        if p.is_file():
            return str(p)
    return str(REPO_ROOT / "models" / "tokenizer.json")


def resolve_model_arg(spec: str):
    """Parse either `label=/path/to/weights` or a known short name like `neutrino-2`."""
    if "=" in spec:
        label, path = spec.split("=", 1)
        return label.strip(), path.strip()
    key = spec.strip()
    p = Path(key)
    if p.is_file():
        return p.stem, str(p)
    rels = KNOWN_WEIGHT_RELS.get(key.lower(), ())
    for rel in rels:
        cand = REPO_ROOT / rel
        if cand.is_file():
            return key, str(cand)
    raise SystemExit(
        f"error: could not resolve model {spec!r}. Pass label=/path/to/weights or install into ./models/."
    )


def cargo_env(shared_target: str) -> dict:
    env = os.environ.copy()
    env["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + env.get("PATH", "")
    env["CARGO_TARGET_DIR"] = shared_target
    return env


def git_single_commit(work: str):
    git_env = os.environ.copy()
    git_env.update(
        {
            "GIT_AUTHOR_NAME": "bench",
            "GIT_AUTHOR_EMAIL": "bench@local",
            "GIT_COMMITTER_NAME": "bench",
            "GIT_COMMITTER_EMAIL": "bench@local",
        }
    )
    subprocess.run(["git", "init", "-q"], cwd=work, env=git_env, check=True)
    subprocess.run(["git", "add", "-A"], cwd=work, env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "snapshot"], cwd=work, env=git_env, check=True)


def write_tree(root: Path, files: dict):
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(content).lstrip("\n"))


# =============================================================================
# PART A: 64K / 128K / 206K Long-Context Parallel Tool Calling
# =============================================================================


def wait_health(port: int, timeout: int = 120) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def post_chat(port: int, messages: list, tools=None, max_tokens: int = 1024) -> dict:
    payload = {
        "model": "cherrin",
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=2400) as r:
        data = json.loads(r.read().decode("utf-8"))
    data["_elapsed_s"] = round(time.time() - t0, 2)
    return data


def build_synthetic_spec_cases(seed: int):
    rng = random.Random(seed)
    syllables = [
        "kor", "vel", "tan", "mir", "sol", "dar", "fen", "lum", "bex", "nav",
        "quor", "zen", "hal", "tor", "vix", "pel", "mar", "ris", "cad", "jon",
    ]
    domains = [
        "transport framing", "stateful replication", "congestion telemetry",
        "key agreement", "merkle audit logs", "distributed leasing",
        "packet pacing", "namespace routing", "deterministic snapshots",
        "quorum membership",
    ]

    def make_filler_doc(idx: int) -> str:
        proto = f"spec-wg-{idx:04d}-00"
        author = f"{rng.choice(syllables).title()} {rng.choice(syllables).title()}{rng.choice(syllables)}"
        domain = domains[idx % len(domains)]
        lines = [
            f"=== DOCUMENT: {proto} ===",
            f"Author: {author}",
            f"Topic: {domain.title()} Extension Profile {idx}",
            f"Abstract: This memo defines routine operational parameters for {domain} profile {idx}.",
            "",
        ]
        for sec in range(1, 7):
            magic = rng.randrange(0x1000, 0xFFFF)
            window = rng.choice([64, 128, 256, 512, 1024, 2048])
            lines.append(
                f"Section {sec}. Operational Notes for {proto}: "
                f"Implementations participating in {domain} exchange periodic heartbeat frames "
                f"tagged with profile identifier 0x{magic:04x} across a sliding window of {window} slots. "
                f"Receivers validate checksum continuity, discard duplicate sequence numbers outside the "
                f"active epoch, and record monotonic latency counters for local diagnostics. "
                f"If a peer fails to acknowledge three consecutive probes within the configured timeout, "
                f"the session transitions to passive recovery and awaits a fresh epoch header before "
                f"resuming normal frame dispatch."
            )
        lines.append(f"=== END {proto} ===\n")
        return "\n".join(lines)

    needles = {
        "early": (
            "draft-verma-kestrel-sponge-00",
            "Elena Verma",
            "KESTREL-257 cubic sponge over GF(257) with 64-lane state and 19-round permutation",
            ["verma"],
            ["kestrel", "257", "sponge"],
        ),
        "mid64": (
            "draft-okafor-albatross-lease-00",
            "Tunde Okafor",
            "ALBATROSS-V2 two-phase fencing lease with GRANT_EPOCH and REVOKE_EPOCH RPCs",
            ["okafor"],
            ["albatross", "grant_epoch", "revoke_epoch"],
        ),
        "late64": (
            "draft-lindholm-cobalt-mux-00",
            "Soren Lindholm",
            "COBALT-MUX credit-based stream multiplexer using 24-bit flow IDs on UDP port 4491",
            ["lindholm"],
            ["cobalt", "4491", "24-bit"],
        ),
        "mid128": (
            "draft-sato-meridian-bundle-00",
            "Kenji Sato",
            "MERIDIAN atomic multi-query DNS bundle opcode 0x3B with strict dependency DAG",
            ["sato"],
            ["meridian", "0x3b", "bundle"],
        ),
        "late128": (
            "draft-petrova-quartz-manifest-00",
            "Nadia Petrova",
            "QUARTZ canonical CBOR license manifest with Ed448 detached attestation",
            ["petrova"],
            ["quartz", "cbor", "ed448"],
        ),
        "mid206": (
            "draft-brenner-halcyon-kem-00",
            "Lukas Brenner",
            "HALCYON hybrid KEM combining ML-KEM-1024 with X448 via SHAKE256 combiner",
            ["brenner"],
            ["halcyon", "ml-kem-1024", "x448"],
        ),
        "late206": (
            "draft-chen-solstice-wal-00",
            "Mei-Ling Chen",
            "SOLSTICE segmented write-ahead log using CRC64-NVME frame footers and 4096-byte pages",
            ["chen"],
            ["solstice", "crc64", "4096"],
        ),
    }

    def format_needle(n) -> str:
        doc_id, author, spec, _, _ = n
        return (
            f"=== DOCUMENT: {doc_id} ===\n"
            f"Author: {author}\n"
            f"Category: Standards Track\n"
            f"Specification Summary: {doc_id} specifies {spec}.\n"
            f"Normative Requirements: Conformant implementations of {doc_id} MUST implement {spec} "
            f"exactly as defined by {author} in this document.\n"
            f"=== END {doc_id} ===\n"
        )

    def assemble(n_docs: int, placements: list):
        docs = [make_filler_doc(i) for i in range(n_docs)]
        expected = []
        for frac, needle in placements:
            pos = max(0, min(n_docs - 1, int(n_docs * frac)))
            docs[pos] = format_needle(needle)
            expected.append((needle[0], needle[3], needle[4]))
        return "\n".join(docs), expected

    return [
        ("64K", *assemble(75, [(0.10, needles["early"]), (0.50, needles["mid64"]), (0.90, needles["late64"])])),
        ("128K", *assemble(150, [(0.10, needles["early"]), (0.50, needles["mid128"]), (0.90, needles["late128"])])),
        ("206K", *assemble(240, [(0.10, needles["early"]), (0.50, needles["mid206"]), (0.90, needles["late206"])])),
    ]


def load_external_cases(corpus_path: str, spec_path: str):
    full_txt = Path(corpus_path).read_text(errors="replace")
    spec = json.loads(Path(spec_path).read_text())
    cases = []
    for entry in spec:
        slice_chars = entry.get("slice_chars")
        doc = full_txt[:slice_chars] if slice_chars else full_txt
        expected = [(e["doc_id"], e["author_tokens"], e["spec_tokens"]) for e in entry["expected"]]
        cases.append((entry["tag"], doc, expected))
    return cases


def run_longctx_tool_suite(
    label: str,
    weights: str,
    binary: str,
    tokenizer: str,
    port: int,
    kv_bits: int,
    draft: str,
    cases: list,
    kv_codec: str | None = None,
):
    print(f"\n================ {label}: PART A (64K / 128K / 206K Long-Context Tool Calling) ================", flush=True)
    log_path = os.path.join(tempfile.gettempdir(), f"cherrin_bench_srv_{label}.log")
    kv_flags = ["--kv-codec", kv_codec] if kv_codec else ["--kv-bits", str(kv_bits)]
    with open(log_path, "w") as log_f:
        proc = subprocess.Popen(
            [
                binary, "--no-auto", "--model", weights, "--tokenizer", tokenizer, "--draft", draft,
                *kv_flags, "serve", "--port", str(port), "--context", "262144",
            ],
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
        results = []
        try:
            if not wait_health(port):
                raise RuntimeError(f"cherrin serve failed to start for {label}; see {log_path}")
            for tag, doc, expected in cases:
                ids_str = ", ".join(x[0] for x in expected)
                user_msg = (
                    f"{doc}\n\n"
                    f"TASK: Using the `record_spec_fact` tool, emit exactly {len(expected)} parallel tool calls — "
                    f"one for each of: {ids_str}. "
                    f"Use the exact doc_id, author name, and core technical specification from the documents above."
                )
                resp = post_chat(port, [{"role": "user", "content": user_msg}], tools=TOOLS, max_tokens=1024)
                choice = resp["choices"][0]
                finish = choice.get("finish_reason")
                tcs = choice["message"].get("tool_calls") or []
                usage = resp.get("usage", {})

                valid_json = 0
                by_id = {}
                for tc in tcs:
                    fn = tc.get("function", {}).get("name")
                    raw_args = tc.get("function", {}).get("arguments", "")
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        if fn == "record_spec_fact" and isinstance(args, dict):
                            valid_json += 1
                            by_id[str(args.get("doc_id", "")).strip().lower()] = args
                    except Exception:
                        pass

                hits = 0
                for doc_id, auth_kw, spec_kw in expected:
                    args = by_id.get(doc_id.lower())
                    if args is None:
                        for k, v in by_id.items():
                            if doc_id.lower() in k or k in doc_id.lower():
                                args = v
                                break
                    ok = False
                    if args:
                        auth_s = str(args.get("author", "")).lower()
                        spec_s = str(args.get("key_spec", "")).lower()
                        ok = any(k in auth_s for k in auth_kw) and any(k in spec_s for k in spec_kw)
                    hits += int(ok)

                rec = {
                    "tag": tag,
                    "prompt_tok": usage.get("prompt_tokens", 0),
                    "reply_tok": usage.get("completion_tokens", 0),
                    "finish": finish,
                    "n_calls": len(tcs),
                    "valid_calls": valid_json,
                    "fact_hits": f"{hits}/{len(expected)}",
                    "elapsed_s": resp["_elapsed_s"],
                }
                results.append(rec)
                print(
                    f"  [{label} {tag}] tok={rec['prompt_tok']} reply={rec['reply_tok']} "
                    f"finish={finish} calls={valid_json}/{len(tcs)} facts={hits}/{len(expected)} "
                    f"time={rec['elapsed_s']}s",
                    flush=True,
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
    return results


# =============================================================================
# PART B: Five Original, Cheat-Proof Agentic Coding Tasks
# =============================================================================


class AgentTask:
    name: str
    summary: str
    max_steps: int = 54

    def setup(self, work: Path) -> dict:
        raise NotImplementedError

    def prompt(self) -> str:
        raise NotImplementedError

    def grade(self, work: Path, meta: dict, env: dict) -> tuple[bool, str]:
        raise NotImplementedError

    def apply_reference_fix(self, work: Path):
        raise NotImplementedError


# --- Task 1: cherrin-bugfix (real Cherrin crate, 2 cross-file bugs) ----------


def _extract_test_blocks(text: str) -> str:
    idx = text.find("#[cfg(test)]")
    return text[idx:] if idx != -1 else ""


class CherrinBugfixTask(AgentTask):
    name = "cherrin-bugfix"
    summary = "Rust: fix 2 cross-file bugs in Cherrin (src/engram.rs + src/adapter.rs)"
    max_steps = 48

    def setup(self, work: Path) -> dict:
        arch = subprocess.Popen(
            ["git", "archive", "HEAD"], cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        tar = subprocess.run(["tar", "-x", "-C", str(work)], stdin=arch.stdout, stderr=subprocess.DEVNULL)
        arch.wait(timeout=30)
        if arch.returncode != 0 or tar.returncode != 0:
            for name in ("Cargo.toml", "Cargo.lock", "src", "tests"):
                src = REPO_ROOT / name
                dst = work / name
                if src.is_dir():
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                elif src.is_file():
                    shutil.copy2(src, dst)

        p1 = work / "src" / "engram.rs"
        s1 = p1.read_text()
        t1 = _extract_test_blocks(s1)
        assert "hidden[i] += coeff * value[i];" in s1
        p1.write_text(s1.replace("hidden[i] += coeff * value[i];", "hidden[i] += 0.0 * value[i];", 1))

        p2 = work / "src" / "adapter.rs"
        s2 = p2.read_text()
        t2 = _extract_test_blocks(s2)
        assert "ensure!(a < b && b <= LAYERS," in s2
        p2.write_text(s2.replace("ensure!(a < b && b <= LAYERS,", "ensure!(a < b && b < LAYERS,", 1))
        return {"tests_engram": t1, "tests_adapter": t2}

    def prompt(self) -> str:
        return (
            "Two unit test modules are failing in this Rust crate (`cargo test --lib engram::tests` "
            "and `cargo test --lib adapter::tests`). Find the two bugs in `src/`, fix both cleanly "
            "without modifying the tests, and verify that both `cargo test --lib engram::tests` and "
            "`cargo test --lib adapter::tests` pass."
        )

    def grade(self, work: Path, meta: dict, env: dict) -> tuple[bool, str]:
        p1 = work / "src" / "engram.rs"
        p2 = work / "src" / "adapter.rs"
        intact = (
            _extract_test_blocks(p1.read_text()) == meta["tests_engram"]
            and _extract_test_blocks(p2.read_text()) == meta["tests_adapter"]
        )
        r1 = subprocess.run(["cargo", "test", "--lib", "engram::tests"], cwd=str(work), env=env, capture_output=True)
        r2 = subprocess.run(["cargo", "test", "--lib", "adapter::tests"], cwd=str(work), env=env, capture_output=True)
        ok = intact and r1.returncode == 0 and r2.returncode == 0
        return ok, f"engram={r1.returncode == 0} adapter={r2.returncode == 0} tests_intact={intact}"

    def apply_reference_fix(self, work: Path):
        p1 = work / "src" / "engram.rs"
        p1.write_text(p1.read_text().replace("hidden[i] += 0.0 * value[i];", "hidden[i] += coeff * value[i];", 1))
        p2 = work / "src" / "adapter.rs"
        p2.write_text(p2.read_text().replace("ensure!(a < b && b < LAYERS,", "ensure!(a < b && b <= LAYERS,", 1))


# --- Task 2: rust-ringlog (3-file binary WAL: CRC, torn-tail, compaction) ----


RINGLOG_HIDDEN_TEST = r"""
use ringlog::{decode_frame, encode_frame, RingLog};
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};

fn temp_path(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("ringlog_hidden_{}_{}.wal", name, std::process::id()));
    let _ = std::fs::remove_file(&p);
    p
}

#[test]
fn crc_covers_seq_and_len_header_bytes() {
    let mut frame = encode_frame(42, b"alpha");
    // Flip a bit in the sequence number (bytes 4..12) without touching payload.
    frame[4] ^= 0x01;
    assert!(decode_frame(&frame).is_err(), "tampered seq must fail CRC check");

    let mut frame2 = encode_frame(7, b"");
    assert_eq!(decode_frame(&frame2).unwrap(), (7, Vec::new(), frame2.len()));
    frame2[5] ^= 0x80;
    assert!(decode_frame(&frame2).is_err(), "tampered empty-payload header must fail CRC");
}

#[test]
fn open_truncates_torn_tail_mid_header_and_mid_payload() {
    let path = temp_path("torn");
    {
        let mut log = RingLog::open(&path).unwrap();
        assert_eq!(log.append(b"first").unwrap(), 1);
        assert_eq!(log.append(b"second").unwrap(), 2);
    }
    // Append a torn 6-byte partial header.
    {
        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(&encode_frame(3, b"third")[..6]).unwrap();
    }
    {
        let mut log = RingLog::open(&path).unwrap();
        let recs = log.iter_records().unwrap();
        assert_eq!(recs, vec![(1, b"first".to_vec()), (2, b"second".to_vec())]);
        // Subsequent append must succeed cleanly after truncation!
        assert_eq!(log.append(b"third-clean").unwrap(), 3);
    }
    // Append a torn mid-payload frame.
    {
        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        let raw = encode_frame(4, b"0123456789abcdef");
        f.write_all(&raw[..raw.len() - 5]).unwrap();
    }
    {
        let log = RingLog::open(&path).unwrap();
        let recs = log.iter_records().unwrap();
        assert_eq!(recs.len(), 3);
        assert_eq!(recs[2], (3, b"third-clean".to_vec()));
    }
    // Corrupt byte inside an existing middle frame must still be treated as corruption/truncation, not silently accepted.
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        let mut data = Vec::new();
        f.read_to_end(&mut data).unwrap();
        // Flip a byte in the last byte of CRC of record 3.
        let last = data.len() - 1;
        data[last] ^= 0xFF;
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&data).unwrap();
    }
    {
        let log = RingLog::open(&path).unwrap();
        let recs = log.iter_records().unwrap();
        assert_eq!(recs, vec![(1, b"first".to_vec()), (2, b"second".to_vec())]);
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn compact_keep_last_preserves_tail_and_monotonic_seq() {
    let path = temp_path("compact");
    {
        let mut log = RingLog::open(&path).unwrap();
        for i in 1..=5 {
            assert_eq!(log.append(format!("msg-{i}").as_bytes()).unwrap(), i);
        }
        log.compact_keep_last(2).unwrap();
        assert_eq!(
            log.iter_records().unwrap(),
            vec![(4, b"msg-4".to_vec()), (5, b"msg-5".to_vec())]
        );
        // Appending after compaction must continue at seq=6, not restart at 3 or 1!
        assert_eq!(log.append(b"msg-6").unwrap(), 6);
    }
    // Reopen and verify persistence + compact_keep_last(0) keeps next_seq monotonic.
    {
        let mut log = RingLog::open(&path).unwrap();
        assert_eq!(
            log.iter_records().unwrap(),
            vec![(4, b"msg-4".to_vec()), (5, b"msg-5".to_vec()), (6, b"msg-6".to_vec())]
        );
        log.compact_keep_last(0).unwrap();
        assert!(log.iter_records().unwrap().is_empty());
        assert_eq!(log.append(b"after-zero").unwrap(), 7);
    }
    let _ = std::fs::remove_file(&path);
}
"""


class RustRinglogTask(AgentTask):
    name = "rust-ringlog"
    summary = "Rust: fix 3 WAL bugs (CRC header coverage, torn-tail recovery, compaction seq)"
    max_steps = 54

    def setup(self, work: Path) -> dict:
        write_tree(
            work,
            {
                "Cargo.toml": """
                    [package]
                    name = "ringlog"
                    version = "0.1.0"
                    edition = "2021"
                """,
                "src/lib.rs": """
                    //! Framed binary write-ahead log (WAL).
                    //!
                    //! Frame wire layout:
                    //!   MAGIC (4 bytes: b"RLG1") | seq (u64 LE) | len (u32 LE) | payload (len bytes) | crc32 (u32 LE)
                    //!
                    //! Spec:
                    //! 1. `crc32` MUST be standard IEEE CRC-32 computed over `[seq_le (8B) || len_le (4B) || payload]`.
                    //! 2. `RingLog::open(path)` MUST scan from byte 0; if a torn or CRC-corrupt trailing frame is
                    //!    encountered, it MUST truncate the file back to the end of the last valid frame instead of
                    //!    failing.
                    //! 3. `RingLog::compact_keep_last(n)` MUST retain the *last* `n` records in order, rewrite the file
                    //!    cleanly, and preserve strictly monotonic sequence numbers (`next_seq` never decreases, even
                    //!    when `n == 0`).
                    pub mod codec;
                    pub mod store;

                    pub use codec::{crc32_ieee, decode_frame, encode_frame, MAGIC};
                    pub use store::RingLog;
                """,
                "src/codec.rs": """
                    pub const MAGIC: &[u8; 4] = b"RLG1";

                    pub fn crc32_ieee(data: &[u8]) -> u32 {
                        let mut crc: u32 = 0xFFFF_FFFF;
                        for &b in data {
                            crc ^= b as u32;
                            for _ in 0..8 {
                                let mask = (crc & 1).wrapping_neg();
                                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                            }
                        }
                        !crc
                    }

                    pub fn encode_frame(seq: u64, payload: &[u8]) -> Vec<u8> {
                        let len = payload.len() as u32;
                        let mut out = Vec::with_capacity(4 + 8 + 4 + payload.len() + 4);
                        out.extend_from_slice(MAGIC);
                        out.extend_from_slice(&seq.to_le_bytes());
                        out.extend_from_slice(&len.to_le_bytes());
                        out.extend_from_slice(payload);
                        // BUG: only hashes payload instead of seq || len || payload!
                        let crc = crc32_ieee(payload);
                        out.extend_from_slice(&crc.to_le_bytes());
                        out
                    }

                    /// Decode one frame from the front of `buf`. Returns `(seq, payload, bytes_consumed)`.
                    pub fn decode_frame(buf: &[u8]) -> Result<(u64, Vec<u8>, usize), String> {
                        if buf.len() < 16 {
                            return Err("truncated header".into());
                        }
                        if &buf[0..4] != MAGIC {
                            return Err("bad magic".into());
                        }
                        let seq = u64::from_le_bytes(buf[4..12].try_into().unwrap());
                        let len = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
                        let total = 16usize.checked_add(len).and_then(|v| v.checked_add(4)).ok_or("length overflow")?;
                        if buf.len() < total {
                            return Err("truncated payload".into());
                        }
                        let payload = &buf[16..16 + len];
                        let stored_crc = u32::from_le_bytes(buf[16 + len..total].try_into().unwrap());
                        // BUG: only hashes payload instead of seq || len || payload!
                        let calc_crc = crc32_ieee(payload);
                        if stored_crc != calc_crc {
                            return Err("crc mismatch".into());
                        }
                        Ok((seq, payload.to_vec(), total))
                    }
                """,
                "src/store.rs": """
                    use crate::codec::{decode_frame, encode_frame};
                    use std::fs::{self, File, OpenOptions};
                    use std::io::Write;
                    use std::path::{Path, PathBuf};

                    pub struct RingLog {
                        path: PathBuf,
                        next_seq: u64,
                    }

                    impl RingLog {
                        pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
                            let path = path.as_ref().to_path_buf();
                            if !path.exists() {
                                File::create(&path).map_err(|e| e.to_string())?;
                                return Ok(Self { path, next_seq: 1 });
                            }
                            let bytes = fs::read(&path).map_err(|e| e.to_string())?;
                            let mut offset = 0usize;
                            let mut last_seq = 0u64;
                            while offset < bytes.len() {
                                // BUG: errors out on torn/corrupt tail instead of truncating to last valid offset!
                                let (seq, _payload, consumed) = decode_frame(&bytes[offset..])?;
                                last_seq = seq;
                                offset += consumed;
                            }
                            Ok(Self { path, next_seq: last_seq + 1 })
                        }

                        pub fn append(&mut self, payload: &[u8]) -> Result<u64, String> {
                            let seq = self.next_seq;
                            let frame = encode_frame(seq, payload);
                            let mut f = OpenOptions::new().create(true).append(true).open(&self.path)
                                .map_err(|e| e.to_string())?;
                            f.write_all(&frame).map_err(|e| e.to_string())?;
                            self.next_seq += 1;
                            Ok(seq)
                        }

                        pub fn iter_records(&self) -> Result<Vec<(u64, Vec<u8>)>, String> {
                            let bytes = fs::read(&self.path).map_err(|e| e.to_string())?;
                            let mut offset = 0usize;
                            let mut out = Vec::new();
                            while offset < bytes.len() {
                                let (seq, payload, consumed) = decode_frame(&bytes[offset..])?;
                                out.push((seq, payload));
                                offset += consumed;
                            }
                            Ok(out)
                        }

                        pub fn compact_keep_last(&mut self, n: usize) -> Result<(), String> {
                            let records = self.iter_records()?;
                            // BUG: keeps the FIRST n records instead of the LAST n, and resets next_seq!
                            let keep: Vec<_> = records.into_iter().take(n).collect();
                            let mut buf = Vec::new();
                            for (seq, payload) in &keep {
                                buf.extend_from_slice(&encode_frame(*seq, payload));
                            }
                            fs::write(&self.path, &buf).map_err(|e| e.to_string())?;
                            self.next_seq = (keep.len() as u64) + 1;
                            Ok(())
                        }
                    }
                """,
                "tests/basic.rs": """
                    use ringlog::{decode_frame, encode_frame, RingLog};
                    use std::fs::OpenOptions;
                    use std::io::Write;

                    #[test]
                    fn header_tamper_fails_crc() {
                        let mut raw = encode_frame(10, b"hello");
                        raw[4] ^= 1;
                        assert!(decode_frame(&raw).is_err());
                    }

                    #[test]
                    fn torn_tail_recovers() {
                        let mut p = std::env::temp_dir();
                        p.push(format!("ringlog_basic_torn_{}.wal", std::process::id()));
                        let _ = std::fs::remove_file(&p);
                        {
                            let mut log = RingLog::open(&p).unwrap();
                            log.append(b"one").unwrap();
                        }
                        {
                            let mut f = OpenOptions::new().append(true).open(&p).unwrap();
                            f.write_all(b"RLG1\\x02\\x00").unwrap();
                        }
                        let log = RingLog::open(&p).unwrap();
                        assert_eq!(log.iter_records().unwrap(), vec![(1, b"one".to_vec())]);
                        let _ = std::fs::remove_file(&p);
                    }

                    #[test]
                    fn compact_keeps_last_and_monotonic_seq() {
                        let mut p = std::env::temp_dir();
                        p.push(format!("ringlog_basic_cmp_{}.wal", std::process::id()));
                        let _ = std::fs::remove_file(&p);
                        let mut log = RingLog::open(&p).unwrap();
                        log.append(b"a").unwrap();
                        log.append(b"b").unwrap();
                        log.append(b"c").unwrap();
                        log.compact_keep_last(1).unwrap();
                        assert_eq!(log.iter_records().unwrap(), vec![(3, b"c".to_vec())]);
                        assert_eq!(log.append(b"d").unwrap(), 4);
                        let _ = std::fs::remove_file(&p);
                    }
                """,
            },
        )
        return {}

    def prompt(self) -> str:
        return (
            "This Rust crate `ringlog` has 3 failing tests (`cargo test`). Read `src/lib.rs`, `src/codec.rs`, "
            "and `src/store.rs`, fix all bugs so the implementation strictly matches the spec in `src/lib.rs` "
            "(including CRC header coverage, torn/corrupt-tail truncation on open, and monotonic `next_seq` "
            "across `compact_keep_last`, even when `n == 0`), and verify `cargo test` passes without altering `tests/`."
        )

    def grade(self, work: Path, meta: dict, env: dict) -> tuple[bool, str]:
        (work / "tests" / "hidden_grader.rs").write_text(RINGLOG_HIDDEN_TEST)
        r = subprocess.run(["cargo", "test", "--test", "hidden_grader"], cwd=str(work), env=env, capture_output=True)
        return r.returncode == 0, f"hidden_grader={r.returncode == 0}"

    def apply_reference_fix(self, work: Path):
        c = work / "src" / "codec.rs"
        c.write_text(
            c.read_text()
            .replace("let crc = crc32_ieee(payload);", "let crc = crc32_ieee(&out[4..]);")
            .replace("let calc_crc = crc32_ieee(payload);", "let calc_crc = crc32_ieee(&buf[4..16 + len]);")
        )
        s = work / "src" / "store.rs"
        s.write_text(
            textwrap.dedent(
                """
                use crate::codec::{decode_frame, encode_frame};
                use std::fs::{self, File, OpenOptions};
                use std::io::Write;
                use std::path::{Path, PathBuf};

                pub struct RingLog {
                    path: PathBuf,
                    next_seq: u64,
                }

                impl RingLog {
                    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
                        let path = path.as_ref().to_path_buf();
                        if !path.exists() {
                            File::create(&path).map_err(|e| e.to_string())?;
                            return Ok(Self { path, next_seq: 1 });
                        }
                        let bytes = fs::read(&path).map_err(|e| e.to_string())?;
                        let mut offset = 0usize;
                        let mut last_seq = 0u64;
                        let mut truncated = false;
                        while offset < bytes.len() {
                            match decode_frame(&bytes[offset..]) {
                                Ok((seq, _payload, consumed)) => {
                                    last_seq = seq;
                                    offset += consumed;
                                }
                                Err(_) => {
                                    truncated = true;
                                    break;
                                }
                            }
                        }
                        if truncated {
                            let f = OpenOptions::new().write(true).open(&path).map_err(|e| e.to_string())?;
                            f.set_len(offset as u64).map_err(|e| e.to_string())?;
                        }
                        Ok(Self { path, next_seq: last_seq + 1 })
                    }

                    pub fn append(&mut self, payload: &[u8]) -> Result<u64, String> {
                        let seq = self.next_seq;
                        let frame = encode_frame(seq, payload);
                        let mut f = OpenOptions::new().create(true).append(true).open(&self.path)
                            .map_err(|e| e.to_string())?;
                        f.write_all(&frame).map_err(|e| e.to_string())?;
                        self.next_seq += 1;
                        Ok(seq)
                    }

                    pub fn iter_records(&self) -> Result<Vec<(u64, Vec<u8>)>, String> {
                        let bytes = fs::read(&self.path).map_err(|e| e.to_string())?;
                        let mut offset = 0usize;
                        let mut out = Vec::new();
                        while offset < bytes.len() {
                            let (seq, payload, consumed) = decode_frame(&bytes[offset..])?;
                            out.push((seq, payload));
                            offset += consumed;
                        }
                        Ok(out)
                    }

                    pub fn compact_keep_last(&mut self, n: usize) -> Result<(), String> {
                        let records = self.iter_records()?;
                        let start = records.len().saturating_sub(n);
                        let keep = &records[start..];
                        let mut buf = Vec::new();
                        for (seq, payload) in keep {
                            buf.extend_from_slice(&encode_frame(*seq, payload));
                        }
                        fs::write(&self.path, &buf).map_err(|e| e.to_string())?;
                        if let Some((last_seq, _)) = records.last() {
                            self.next_seq = self.next_seq.max(last_seq + 1);
                        }
                        Ok(())
                    }
                }
                """
            ).lstrip("\n")
        )


# --- Task 3: rust-mini-expr (greenfield recursive-descent parser + CLI) ------


MINI_EXPR_HIDDEN_TEST = r"""
use mini_expr::Engine;
use std::io::Write;
use std::process::{Command, Stdio};

fn approx(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "expected {b}, got {a}");
}

#[test]
fn precedence_power_unary_and_builtins() {
    let mut e = Engine::new();
    approx(e.eval_line("2 + 3 * 4").unwrap().unwrap(), 14.0);
    approx(e.eval_line("(2 + 3) * 4").unwrap().unwrap(), 20.0);
    // Right-associative power: 2 ^ (3 ^ 2) = 512
    approx(e.eval_line("2 ^ 3 ^ 2").unwrap().unwrap(), 512.0);
    // Unary minus binds looser than ^ and tighter than *: -(2 ^ 2) = -4
    approx(e.eval_line("-2 ^ 2").unwrap().unwrap(), -4.0);
    approx(e.eval_line("(-2) ^ 2").unwrap().unwrap(), 4.0);
    approx(e.eval_line("10 % 3 + 1").unwrap().unwrap(), 2.0);
    approx(e.eval_line("clamp(max(-5, abs(-3) * 4), 0, 10)").unwrap().unwrap(), 10.0);
    approx(e.eval_line("min(7.5, clamp(-2, 1, 5))").unwrap().unwrap(), 1.0);
}

#[test]
fn variables_comments_and_errors() {
    let mut e = Engine::new();
    assert_eq!(e.eval_line("   # just a comment").unwrap(), None);
    approx(e.eval_line("let x = 3 + 4 # inline comment").unwrap().unwrap(), 7.0);
    approx(e.eval_line("let y = x * 2").unwrap().unwrap(), 14.0);
    approx(e.eval_line("let x = y - 1").unwrap().unwrap(), 13.0);
    approx(e.eval_line("x + y").unwrap().unwrap(), 27.0);
    assert!(e.eval_line("1 / 0").is_err());
    assert!(e.eval_line("5 % 0").is_err());
    assert!(e.eval_line("unknown_var + 1").is_err());
    assert!(e.eval_line("(1 + 2").is_err());
    assert!(e.eval_line("1 + 2 3").is_err());
    assert!(e.eval_line("abs(1, 2)").is_err());
}

#[test]
fn cli_evaluates_stdin_lines() {
    let bin = env!("CARGO_BIN_EXE_mini_expr");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        stdin.write_all(b"let a = 6\na * 7\n# skip\n2 ^ 3 ^ 2\n").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let lines: Vec<&str> = std::str::from_utf8(&out.stdout).unwrap().lines().collect();
    assert_eq!(lines.len(), 3, "got stdout: {:?}", lines);
    approx(lines[0].parse().unwrap(), 6.0);
    approx(lines[1].parse().unwrap(), 42.0);
    approx(lines[2].parse().unwrap(), 512.0);
}
"""


class RustMiniExprTask(AgentTask):
    name = "rust-mini-expr"
    summary = "Rust: greenfield recursive-descent expression parser, let bindings & CLI"
    max_steps = 64

    def setup(self, work: Path) -> dict:
        write_tree(
            work,
            {
                "Cargo.toml": """
                    [package]
                    name = "mini_expr"
                    version = "0.1.0"
                    edition = "2021"
                """,
                "README.md": """
                    # mini_expr Specification

                    Implement `Engine` in `src/lib.rs` and the stdin CLI in `src/main.rs` using only the Rust stdlib.

                    ## Public API (`src/lib.rs`)
                    - `pub struct Engine`
                    - `impl Engine { pub fn new() -> Self; pub fn eval_line(&mut self, input: &str) -> Result<Option<f64>, String>; }`

                    ## Language Rules
                    - Strip comments starting with `#` to end-of-line. Blank/comment-only lines return `Ok(None)`.
                    - Statements: either `let <ident> = <expr>` (stores variable and returns `Ok(Some(value))`) or `<expr>` (returns `Ok(Some(value))`).
                    - Numbers: integer or decimal floats (`42`, `3.14`).
                    - Identifiers: `[A-Za-z_][A-Za-z0-9_]*`.
                    - Operators from lowest to highest precedence:
                      1. `+`, `-` (left-associative)
                      2. `*`, `/`, `%` (left-associative; `/` or `%` by `0.0` MUST return `Err(...)`)
                      3. Unary `+`, `-` (e.g. `-2 ^ 2 == -(2 ^ 2) == -4`)
                      4. `^` (right-associative, e.g. `2 ^ 3 ^ 2 == 512`)
                      5. Parentheses `(...)`, literals, variables, function calls
                    - Built-in functions (check exact arity, error on mismatch):
                      - `min(a, b)`, `max(a, b)`, `abs(x)`, `clamp(x, lo, hi)`
                    - Return `Err(...)` on undefined variables, unknown functions, bad arity, unbalanced parentheses, or trailing tokens.

                    ## CLI (`src/main.rs`)
                    - Read lines from stdin; evaluate each with one persistent `Engine`.
                    - For `Ok(Some(v))`, print `v` on its own line to stdout.
                    - For `Ok(None)`, print nothing.
                    - For `Err(e)`, print `ERR: {e}` to stderr and exit non-zero at the end.
                """,
                "src/lib.rs": """
                    use std::collections::HashMap;

                    pub struct Engine {
                        vars: HashMap<String, f64>,
                    }

                    impl Default for Engine {
                        fn default() -> Self {
                            Self::new()
                        }
                    }

                    impl Engine {
                        pub fn new() -> Self {
                            Self { vars: HashMap::new() }
                        }

                        pub fn eval_line(&mut self, _input: &str) -> Result<Option<f64>, String> {
                            let _ = &self.vars;
                            Err("not implemented".into())
                        }
                    }
                """,
                "src/main.rs": """
                    fn main() {
                        eprintln!("ERR: not implemented");
                        std::process::exit(1);
                    }
                """,
                "tests/smoke.rs": """
                    use mini_expr::Engine;

                    #[test]
                    fn smoke_arithmetic_and_let() {
                        let mut eng = Engine::new();
                        assert_eq!(eng.eval_line("1 + 2 * 3").unwrap(), Some(7.0));
                        assert_eq!(eng.eval_line("let x = 5").unwrap(), Some(5.0));
                        assert_eq!(eng.eval_line("x ^ 2").unwrap(), Some(25.0));
                    }
                """,
            },
        )
        return {}

    def prompt(self) -> str:
        return (
            "Read `README.md`, `src/lib.rs`, `src/main.rs`, and `tests/smoke.rs`. Implement the complete "
            "`mini_expr` library (`Engine::new`, `Engine::eval_line`) and stdin CLI in `src/main.rs` "
            "matching every requirement in `README.md` (precedence, right-associative `^`, unary `-`, "
            "`let` bindings, `#` comments, `min`/`max`/`abs`/`clamp`, error handling), and verify `cargo test` passes."
        )

    def grade(self, work: Path, meta: dict, env: dict) -> tuple[bool, str]:
        (work / "tests" / "hidden_grader.rs").write_text(MINI_EXPR_HIDDEN_TEST)
        r = subprocess.run(["cargo", "test", "--test", "hidden_grader"], cwd=str(work), env=env, capture_output=True)
        return r.returncode == 0, f"hidden_grader={r.returncode == 0}"

    def apply_reference_fix(self, work: Path):
        write_tree(
            work,
            {
                "src/lib.rs": """
                    use std::collections::HashMap;

                    pub struct Engine {
                        vars: HashMap<String, f64>,
                    }

                    impl Default for Engine {
                        fn default() -> Self {
                            Self::new()
                        }
                    }

                    #[derive(Debug, Clone, PartialEq)]
                    enum Tok {
                        Num(f64),
                        Ident(String),
                        Plus, Minus, Star, Slash, Percent, Caret,
                        LParen, RParen, Comma, Eq,
                    }

                    fn lex(s: &str) -> Result<Vec<Tok>, String> {
                        let b = s.as_bytes();
                        let mut i = 0;
                        let mut out = Vec::new();
                        while i < b.len() {
                            let c = b[i] as char;
                            if c.is_ascii_whitespace() {
                                i += 1;
                                continue;
                            }
                            if c.is_ascii_digit() || c == '.' {
                                let start = i;
                                while i < b.len() && ((b[i] as char).is_ascii_digit() || b[i] == b'.') {
                                    i += 1;
                                }
                                let n: f64 = s[start..i].parse().map_err(|_| format!("bad number: {}", &s[start..i]))?;
                                out.push(Tok::Num(n));
                            } else if c.is_ascii_alphabetic() || c == '_' {
                                let start = i;
                                while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') {
                                    i += 1;
                                }
                                out.push(Tok::Ident(s[start..i].to_string()));
                            } else {
                                let tok = match c {
                                    '+' => Tok::Plus,
                                    '-' => Tok::Minus,
                                    '*' => Tok::Star,
                                    '/' => Tok::Slash,
                                    '%' => Tok::Percent,
                                    '^' => Tok::Caret,
                                    '(' => Tok::LParen,
                                    ')' => Tok::RParen,
                                    ',' => Tok::Comma,
                                    '=' => Tok::Eq,
                                    _ => return Err(format!("unexpected char: {c}")),
                                };
                                out.push(tok);
                                i += 1;
                            }
                        }
                        Ok(out)
                    }

                    struct Parser<'a> {
                        toks: &'a [Tok],
                        pos: usize,
                        vars: &'a HashMap<String, f64>,
                    }

                    impl<'a> Parser<'a> {
                        fn peek(&self) -> Option<&Tok> {
                            self.toks.get(self.pos)
                        }
                        fn bump(&mut self) -> Option<Tok> {
                            let t = self.toks.get(self.pos).cloned();
                            if t.is_some() {
                                self.pos += 1;
                            }
                            t
                        }
                        fn parse_add(&mut self) -> Result<f64, String> {
                            let mut v = self.parse_mul()?;
                            while let Some(t) = self.peek() {
                                match t {
                                    Tok::Plus => { self.bump(); v += self.parse_mul()?; }
                                    Tok::Minus => { self.bump(); v -= self.parse_mul()?; }
                                    _ => break,
                                }
                            }
                            Ok(v)
                        }
                        fn parse_mul(&mut self) -> Result<f64, String> {
                            let mut v = self.parse_unary()?;
                            while let Some(t) = self.peek() {
                                match t {
                                    Tok::Star => { self.bump(); v *= self.parse_unary()?; }
                                    Tok::Slash => {
                                        self.bump();
                                        let r = self.parse_unary()?;
                                        if r == 0.0 { return Err("division by zero".into()); }
                                        v /= r;
                                    }
                                    Tok::Percent => {
                                        self.bump();
                                        let r = self.parse_unary()?;
                                        if r == 0.0 { return Err("modulo by zero".into()); }
                                        v %= r;
                                    }
                                    _ => break,
                                }
                            }
                            Ok(v)
                        }
                        fn parse_unary(&mut self) -> Result<f64, String> {
                            match self.peek() {
                                Some(Tok::Plus) => { self.bump(); self.parse_unary() }
                                Some(Tok::Minus) => { self.bump(); Ok(-self.parse_unary()?) }
                                _ => self.parse_pow(),
                            }
                        }
                        fn parse_pow(&mut self) -> Result<f64, String> {
                            let base = self.parse_primary()?;
                            if matches!(self.peek(), Some(Tok::Caret)) {
                                self.bump();
                                let exp = self.parse_unary()?;
                                Ok(base.powf(exp))
                            } else {
                                Ok(base)
                            }
                        }
                        fn parse_primary(&mut self) -> Result<f64, String> {
                            match self.bump() {
                                Some(Tok::Num(n)) => Ok(n),
                                Some(Tok::LParen) => {
                                    let v = self.parse_add()?;
                                    if !matches!(self.bump(), Some(Tok::RParen)) {
                                        return Err("expected ')'".into());
                                    }
                                    Ok(v)
                                }
                                Some(Tok::Ident(name)) => {
                                    if matches!(self.peek(), Some(Tok::LParen)) {
                                        self.bump();
                                        let mut args = Vec::new();
                                        if !matches!(self.peek(), Some(Tok::RParen)) {
                                            loop {
                                                args.push(self.parse_add()?);
                                                if matches!(self.peek(), Some(Tok::Comma)) {
                                                    self.bump();
                                                } else {
                                                    break;
                                                }
                                            }
                                        }
                                        if !matches!(self.bump(), Some(Tok::RParen)) {
                                            return Err("expected ')' after args".into());
                                        }
                                        match (name.as_str(), args.as_slice()) {
                                            ("min", [a, b]) => Ok(a.min(*b)),
                                            ("max", [a, b]) => Ok(a.max(*b)),
                                            ("abs", [x]) => Ok(x.abs()),
                                            ("clamp", [x, lo, hi]) => Ok(x.max(*lo).min(*hi)),
                                            _ => Err(format!("unknown function or bad arity: {name}")),
                                        }
                                    } else {
                                        self.vars.get(&name).copied().ok_or_else(|| format!("undefined variable: {name}"))
                                    }
                                }
                                _ => Err("unexpected token".into()),
                            }
                        }
                    }

                    impl Engine {
                        pub fn new() -> Self {
                            Self { vars: HashMap::new() }
                        }

                        pub fn eval_line(&mut self, input: &str) -> Result<Option<f64>, String> {
                            let code = input.split('#').next().unwrap_or("").trim();
                            if code.is_empty() {
                                return Ok(None);
                            }
                            let toks = lex(code)?;
                            if toks.is_empty() {
                                return Ok(None);
                            }
                            if matches!(toks.first(), Some(Tok::Ident(k)) if k == "let") {
                                let name = match toks.get(1) {
                                    Some(Tok::Ident(n)) => n.clone(),
                                    _ => return Err("expected variable name after let".into()),
                                };
                                if !matches!(toks.get(2), Some(Tok::Eq)) {
                                    return Err("expected '=' after variable name".into());
                                }
                                let mut p = Parser { toks: &toks[3..], pos: 0, vars: &self.vars };
                                let v = p.parse_add()?;
                                if p.pos != p.toks.len() {
                                    return Err("trailing tokens".into());
                                }
                                self.vars.insert(name, v);
                                Ok(Some(v))
                            } else {
                                let mut p = Parser { toks: &toks, pos: 0, vars: &self.vars };
                                let v = p.parse_add()?;
                                if p.pos != p.toks.len() {
                                    return Err("trailing tokens".into());
                                }
                                Ok(Some(v))
                            }
                        }
                    }
                """,
                "src/main.rs": """
                    use mini_expr::Engine;
                    use std::io::{self, BufRead};

                    fn main() {
                        let stdin = io::stdin();
                        let mut eng = Engine::new();
                        let mut had_err = false;
                        for line in stdin.lock().lines() {
                            let line = line.unwrap();
                            match eng.eval_line(&line) {
                                Ok(Some(v)) => println!("{v}"),
                                Ok(None) => {}
                                Err(e) => {
                                    eprintln!("ERR: {e}");
                                    had_err = true;
                                }
                            }
                        }
                        if had_err {
                            std::process::exit(1);
                        }
                    }
                """,
            },
        )


# --- Task 4: py-dag-scheduler (Python 3-file DAG scheduler) ------------------


DAG_HIDDEN_TEST = r"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scheduler.executor import run_dag
from scheduler.graph import CycleError, Task, parallel_layers, topological_order


class TestDagHidden(unittest.TestCase):
    def test_disconnected_cycle_detected(self):
        tasks = [
            Task("root", priority=1, deps=[]),
            Task("c1", priority=1, deps=["c2"]),
            Task("c2", priority=1, deps=["c1"]),
        ]
        with self.assertRaises(CycleError):
            topological_order(tasks)

    def test_priority_and_lex_tiebreak(self):
        tasks = [
            Task("z_low", priority=1, deps=[]),
            Task("b_high", priority=10, deps=[]),
            Task("a_high", priority=10, deps=[]),
            Task("after_a", priority=5, deps=["a_high"]),
            Task("c_mid", priority=5, deps=[]),
        ]
        order = topological_order(tasks)
        self.assertEqual(order, ["a_high", "b_high", "after_a", "c_mid", "z_low"])

    def test_parallel_layers_and_cli_dry_run(self):
        spec = [
            {"id": "t3", "priority": 1, "deps": ["t1", "t2"]},
            {"id": "t2", "priority": 5, "deps": []},
            {"id": "t1", "priority": 5, "deps": []},
            {"id": "t4", "priority": 2, "deps": ["t1"]},
        ]
        tasks = [Task(s["id"], priority=s["priority"], deps=s["deps"]) for s in spec]
        self.assertEqual(parallel_layers(tasks), [["t1", "t2"], ["t4", "t3"]])

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(spec, tf)
            path = tf.name
        try:
            res = subprocess.run(
                [sys.executable, "-m", "scheduler.cli", path, "--dry-run"],
                capture_output=True, text=True, check=True,
            )
            data = json.loads(res.stdout)
            self.assertEqual(data["order"], ["t1", "t2", "t4", "t3"])
            self.assertEqual(data["layers"], [["t1", "t2"], ["t4", "t3"]])
        finally:
            Path(path).unlink(missing_ok=True)

    def test_retries_backoff_and_downstream_skip(self):
        tasks = [
            Task("flaky", priority=5, deps=[], max_retries=2, base_delay=0.5),
            Task("after_flaky", priority=1, deps=["flaky"]),
            Task("doomed", priority=4, deps=[], max_retries=1, base_delay=1.0),
            Task("blocked", priority=1, deps=["doomed"]),
            Task("independent", priority=1, deps=[]),
        ]
        calls = {}

        def runner(tid):
            calls[tid] = calls.get(tid, 0) + 1
            if tid == "flaky" and calls[tid] <= 2:
                raise RuntimeError("transient")
            if tid == "doomed":
                raise RuntimeError("permanent")
            return f"ok:{tid}"

        report = run_dag(tasks, runner)
        self.assertEqual(report["flaky"]["status"], "ok")
        self.assertEqual(report["flaky"]["attempts"], 3)
        self.assertEqual(report["flaky"]["backoffs"], [0.5, 1.0])
        self.assertEqual(report["after_flaky"]["status"], "ok")
        self.assertEqual(report["doomed"]["status"], "failed")
        self.assertEqual(report["doomed"]["attempts"], 2)
        self.assertEqual(report["doomed"]["backoffs"], [1.0])
        self.assertEqual(report["blocked"]["status"], "skipped")
        self.assertEqual(report["blocked"]["attempts"], 0)
        self.assertEqual(report["independent"]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
"""


class PyDagSchedulerTask(AgentTask):
    name = "py-dag-scheduler"
    summary = "Python: fix DAG cycle/priority bugs & add retry backoff + --dry-run CLI"
    max_steps = 54

    def setup(self, work: Path) -> dict:
        write_tree(
            work,
            {
                "README.md": """
                    # scheduler

                    Fix the bugs and complete the missing features in `scheduler/`:
                    1. `topological_order(tasks)` MUST detect *all* cycles (including disconnected cycles with no
                       zero-in-degree nodes) and raise `CycleError`.
                    2. Ready tasks MUST always be popped in order `(-priority, task_id)` (highest priority first,
                       lexicographically smallest `id` on ties).
                    3. `parallel_layers(tasks)` MUST return a list of waves (`list[list[str]]`), where wave `k`
                       contains all tasks whose dependencies finished in waves `< k`, sorted by `(-priority, id)`.
                       Raise `CycleError` on cycles.
                    4. `run_dag(tasks, runner)` MUST execute in `topological_order`:
                       - If any dependency of a task did not finish with `"ok"`, mark the task
                         `{"status": "skipped", "attempts": 0, "backoffs": []}` without calling `runner`.
                       - Otherwise retry up to `task.max_retries` times on exception (total attempts up to
                         `1 + max_retries`), recording backoff delays `base_delay * (2 ** retry_idx)` into
                         `"backoffs"` (do NOT actually sleep).
                       - Return `{task_id: {"status": "ok"|"failed"|"skipped", "attempts": int, "backoffs": list[float]}}`.
                    5. `python3 -m scheduler.cli <tasks.json> --dry-run` MUST print JSON
                       `{"order": topological_order(tasks), "layers": parallel_layers(tasks)}`.
                """,
                "scheduler/__init__.py": "",
                "scheduler/graph.py": """
                    from dataclasses import dataclass, field


                    class CycleError(ValueError):
                        pass


                    @dataclass
                    class Task:
                        id: str
                        priority: int = 0
                        deps: list[str] = field(default_factory=list)
                        max_retries: int = 0
                        base_delay: float = 0.0


                    def topological_order(tasks: list[Task]) -> list[str]:
                        by_id = {t.id: t for t in tasks}
                        indeg = {t.id: 0 for t in tasks}
                        children = {t.id: [] for t in tasks}
                        for t in tasks:
                            for d in t.deps:
                                children[d].append(t.id)
                                indeg[t.id] += 1
                        # BUG 1: breaks ties by insertion order, not (-priority, id)
                        ready = [t.id for t in tasks if indeg[t.id] == 0]
                        order = []
                        while ready:
                            cur = ready.pop(0)
                            order.append(cur)
                            for ch in children[cur]:
                                indeg[ch] -= 1
                                if indeg[ch] == 0:
                                    ready.append(ch)
                        # BUG 2: forgets to raise CycleError when len(order) != len(tasks)!
                        return order


                    def parallel_layers(tasks: list[Task]) -> list[list[str]]:
                        raise NotImplementedError("parallel_layers not implemented")
                """,
                "scheduler/executor.py": """
                    from scheduler.graph import Task, topological_order


                    def run_dag(tasks: list[Task], runner) -> dict:
                        by_id = {t.id: t for t in tasks}
                        order = topological_order(tasks)
                        report = {}
                        for tid in order:
                            # BUG: no skip-on-failed-dep and no retry/backoff support!
                            try:
                                runner(tid)
                                report[tid] = {"status": "ok", "attempts": 1, "backoffs": []}
                            except Exception:
                                report[tid] = {"status": "failed", "attempts": 1, "backoffs": []}
                        return report
                """,
                "scheduler/cli.py": """
                    import argparse
                    import json
                    from pathlib import Path
                    from scheduler.graph import Task, topological_order


                    def main():
                        ap = argparse.ArgumentParser()
                        ap.add_argument("spec")
                        ap.add_argument("--dry-run", action="store_true")
                        args = ap.parse_args()
                        raw = json.loads(Path(args.spec).read_text())
                        tasks = [Task(r["id"], priority=r.get("priority", 0), deps=r.get("deps", [])) for r in raw]
                        print(json.dumps({"order": topological_order(tasks)}))


                    if __name__ == "__main__":
                        main()
                """,
                "tests/test_basic.py": """
                    import unittest
                    from scheduler.graph import CycleError, Task, parallel_layers, topological_order
                    from scheduler.executor import run_dag


                    class TestBasic(unittest.TestCase):
                        def test_cycle(self):
                            with self.assertRaises(CycleError):
                                topological_order([Task("a", deps=["b"]), Task("b", deps=["a"])])

                        def test_priority(self):
                            self.assertEqual(
                                topological_order([Task("b", priority=2), Task("a", priority=2), Task("c", priority=5)]),
                                ["c", "a", "b"],
                            )

                        def test_layers_and_retry(self):
                            tasks = [Task("a", max_retries=1, base_delay=0.25), Task("b", deps=["a"])]
                            self.assertEqual(parallel_layers(tasks), [["a"], ["b"]])
                            n = {"a": 0}
                            def fn(tid):
                                if tid == "a":
                                    n["a"] += 1
                                    if n["a"] == 1:
                                        raise RuntimeError("boom")
                            rep = run_dag(tasks, fn)
                            self.assertEqual(rep["a"], {"status": "ok", "attempts": 2, "backoffs": [0.25]})
                            self.assertEqual(rep["b"]["status"], "ok")


                    if __name__ == "__main__":
                        unittest.main()
                """,
            },
        )
        return {}

    def prompt(self) -> str:
        return (
            "Read `README.md`, `scheduler/*.py`, and `tests/test_basic.py`. Fix all bugs and implement the "
            "missing features (`CycleError` on all cycles, `(-priority, id)` ordering, `parallel_layers`, "
            "`run_dag` retries + exponential backoff recording + skipping downstream tasks of failed deps, and "
            "`scheduler.cli --dry-run` JSON output), then verify `python3 -m unittest discover -s tests` passes."
        )

    def grade(self, work: Path, meta: dict, env: dict) -> tuple[bool, str]:
        (work / "tests" / "test_hidden.py").write_text(DAG_HIDDEN_TEST)
        r = subprocess.run(
            [sys.executable, "-m", "unittest", "tests/test_hidden.py"], cwd=str(work), capture_output=True
        )
        return r.returncode == 0, f"hidden_unittest={r.returncode == 0}"

    def apply_reference_fix(self, work: Path):
        write_tree(
            work,
            {
                "scheduler/graph.py": """
                    import heapq
                    from dataclasses import dataclass, field


                    class CycleError(ValueError):
                        pass


                    @dataclass
                    class Task:
                        id: str
                        priority: int = 0
                        deps: list[str] = field(default_factory=list)
                        max_retries: int = 0
                        base_delay: float = 0.0


                    def topological_order(tasks: list[Task]) -> list[str]:
                        by_id = {t.id: t for t in tasks}
                        indeg = {t.id: 0 for t in tasks}
                        children = {t.id: [] for t in tasks}
                        for t in tasks:
                            for d in t.deps:
                                children[d].append(t.id)
                                indeg[t.id] += 1
                        heap = [(-by_id[tid].priority, tid) for tid, deg in indeg.items() if deg == 0]
                        heapq.heapify(heap)
                        order = []
                        while heap:
                            _, cur = heapq.heappop(heap)
                            order.append(cur)
                            for ch in children[cur]:
                                indeg[ch] -= 1
                                if indeg[ch] == 0:
                                    heapq.heappush(heap, (-by_id[ch].priority, ch))
                        if len(order) != len(tasks):
                            raise CycleError("cycle detected in task graph")
                        return order


                    def parallel_layers(tasks: list[Task]) -> list[list[str]]:
                        by_id = {t.id: t for t in tasks}
                        indeg = {t.id: 0 for t in tasks}
                        children = {t.id: [] for t in tasks}
                        for t in tasks:
                            for d in t.deps:
                                children[d].append(t.id)
                                indeg[t.id] += 1
                        cur_wave = sorted(
                            [tid for tid, deg in indeg.items() if deg == 0],
                            key=lambda tid: (-by_id[tid].priority, tid),
                        )
                        layers = []
                        seen = 0
                        while cur_wave:
                            layers.append(cur_wave)
                            seen += len(cur_wave)
                            nxt = []
                            for tid in cur_wave:
                                for ch in children[tid]:
                                    indeg[ch] -= 1
                                    if indeg[ch] == 0:
                                        nxt.append(ch)
                            cur_wave = sorted(nxt, key=lambda tid: (-by_id[tid].priority, tid))
                        if seen != len(tasks):
                            raise CycleError("cycle detected in task graph")
                        return layers
                """,
                "scheduler/executor.py": """
                    from scheduler.graph import Task, topological_order


                    def run_dag(tasks: list[Task], runner) -> dict:
                        by_id = {t.id: t for t in tasks}
                        order = topological_order(tasks)
                        report = {}
                        for tid in order:
                            task = by_id[tid]
                            if any(report[d]["status"] != "ok" for d in task.deps):
                                report[tid] = {"status": "skipped", "attempts": 0, "backoffs": []}
                                continue
                            attempts = 0
                            backoffs = []
                            ok = False
                            for attempt in range(task.max_retries + 1):
                                attempts += 1
                                try:
                                    runner(tid)
                                    ok = True
                                    break
                                except Exception:
                                    if attempt < task.max_retries:
                                        backoffs.append(task.base_delay * (2 ** attempt))
                            report[tid] = {
                                "status": "ok" if ok else "failed",
                                "attempts": attempts,
                                "backoffs": backoffs,
                            }
                        return report
                """,
                "scheduler/cli.py": """
                    import argparse
                    import json
                    from pathlib import Path
                    from scheduler.graph import Task, parallel_layers, topological_order


                    def main():
                        ap = argparse.ArgumentParser()
                        ap.add_argument("spec")
                        ap.add_argument("--dry-run", action="store_true")
                        args = ap.parse_args()
                        raw = json.loads(Path(args.spec).read_text())
                        tasks = [Task(r["id"], priority=r.get("priority", 0), deps=r.get("deps", [])) for r in raw]
                        out = {"order": topological_order(tasks)}
                        if args.dry_run:
                            out["layers"] = parallel_layers(tasks)
                        print(json.dumps(out))


                    if __name__ == "__main__":
                        main()
                """,
            },
        )


# --- Task 5: py-config-cascade (Python 4-file INI inheritance + interp) ------


CONFIG_HIDDEN_TEST = r"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cfgkit.merger import ConfigCycleError, ConfigKeyError, resolve_all
from cfgkit.parser import parse_ini

SAMPLE = r'''
[root]
host = "db.internal" # primary host
color = "#ff00aa" # keep hash inside quotes
note = "a=b \"quoted\" # stay" # trailing comment
port = 5432

[tier1 : root]
port = 6432

[tier2 : tier1]
dsn = "postgres://${tier1.host}:${tier2.port}/app"

[prod : tier2]
banner = "color=${root.color} dsn=${prod.dsn}"
'''


class TestConfigCascadeHidden(unittest.TestCase):
    def test_deep_inheritance_quotes_and_interpolation(self):
        raw = parse_ini(SAMPLE)
        resolved = resolve_all(raw)
        self.assertEqual(resolved["root"]["color"], "#ff00aa")
        self.assertEqual(resolved["root"]["note"], 'a=b "quoted" # stay')
        self.assertEqual(resolved["prod"]["host"], "db.internal")
        self.assertEqual(resolved["prod"]["port"], "6432")
        self.assertEqual(resolved["prod"]["dsn"], "postgres://db.internal:6432/app")
        self.assertEqual(
            resolved["prod"]["banner"],
            "color=#ff00aa dsn=postgres://db.internal:6432/app",
        )

    def test_section_cycle_raises(self):
        raw = parse_ini("[a : b]\nx = 1\n[b : a]\ny = 2\n")
        with self.assertRaises(ConfigCycleError):
            resolve_all(raw)

    def test_interpolation_cycle_and_missing_key(self):
        raw = parse_ini("[a]\nx = ${a.y}\ny = ${a.x}\n")
        with self.assertRaises(ConfigCycleError):
            resolve_all(raw)
        raw2 = parse_ini("[a]\nx = ${a.nope}\n")
        with self.assertRaises(ConfigKeyError):
            resolve_all(raw2)

    def test_cli_resolve_and_error_exit(self):
        with tempfile.NamedTemporaryFile("w", suffix=".ini", delete=False) as tf:
            tf.write(SAMPLE)
            p = tf.name
        try:
            r = subprocess.run(
                [sys.executable, "-m", "cfgkit.cli", p, "--section", "prod", "--json"],
                capture_output=True, text=True, check=True,
            )
            data = json.loads(r.stdout)
            self.assertEqual(data["dsn"], "postgres://db.internal:6432/app")
            r_bad = subprocess.run(
                [sys.executable, "-m", "cfgkit.cli", p, "--section", "missing", "--json"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(r_bad.returncode, 0)
        finally:
            Path(p).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
"""


class PyConfigCascadeTask(AgentTask):
    name = "py-config-cascade"
    summary = "Python: fix 4-file INI inheritance, quoted comments & ${sec.key} interpolation"
    max_steps = 54

    def setup(self, work: Path) -> dict:
        write_tree(
            work,
            {
                "README.md": """
                    # cfgkit

                    Fix all bugs in `cfgkit/`:
                    1. `cfgkit/parser.py` (`parse_ini`):
                       - Parse `[section]` and `[child : parent]` headers.
                       - Support unquoted values (`port = 5432 # comment`) and double-quoted values
                         (`color = "#ff00aa" # comment`, with `\\"` and `\\\\` escapes). `#` inside double quotes
                         is part of the value, NOT a comment!
                    2. `cfgkit/merger.py` (`resolve_all`):
                       - Resolve arbitrarily deep `[child : parent]` inheritance chains (child overrides parent).
                       - Raise `ConfigCycleError` on cyclic section inheritance and `ConfigKeyError` on unknown parent.
                       - Expand `${section.key}` references using resolved (inherited) values, recursively if needed.
                       - Raise `ConfigCycleError` on interpolation cycles and `ConfigKeyError` on missing section/key.
                    3. `cfgkit/cli.py`:
                       - `python3 -m cfgkit.cli <file> --section <name> --json` prints the resolved section dict as JSON
                         and exits non-zero if the section is missing or resolution raises an error.
                """,
                "cfgkit/__init__.py": "",
                "cfgkit/parser.py": """
                    from __future__ import annotations
                    from dataclasses import dataclass, field


                    @dataclass
                    class RawSection:
                        name: str
                        parent: str | None = None
                        values: dict[str, str] = field(default_factory=dict)


                    def parse_ini(text: str) -> dict[str, RawSection]:
                        sections: dict[str, RawSection] = {}
                        cur: RawSection | None = None
                        for raw_line in text.splitlines():
                            # BUG: naively strips everything after '#' even inside quotes!
                            line = raw_line.split("#", 1)[0].strip()
                            if not line:
                                continue
                            if line.startswith("[") and line.endswith("]"):
                                header = line[1:-1].strip()
                                if ":" in header:
                                    name, parent = [p.strip() for p in header.split(":", 1)]
                                else:
                                    name, parent = header, None
                                cur = RawSection(name=name, parent=parent)
                                sections[name] = cur
                            elif "=" in line and cur is not None:
                                k, v = line.split("=", 1)
                                cur.values[k.strip()] = v.strip().strip('"')
                        return sections
                """,
                "cfgkit/merger.py": r"""
                    import re
                    from cfgkit.parser import RawSection

                    REF_RE = re.compile(r"\$\{([A-Za-z0-9_\-]+)\.([A-Za-z0-9_\-]+)\}")


                    class ConfigCycleError(ValueError):
                        pass


                    class ConfigKeyError(KeyError):
                        pass


                    def resolve_all(sections: dict[str, RawSection]) -> dict[str, dict[str, str]]:
                        # BUG: only resolves 1 level of inheritance, no cycle check, no recursive interpolation!
                        merged: dict[str, dict[str, str]] = {}
                        for name, sec in sections.items():
                            vals = {}
                            if sec.parent:
                                vals.update(sections[sec.parent].values)
                            vals.update(sec.values)
                            merged[name] = vals
                        return merged
                """,
                "cfgkit/formatter.py": """
                    import json


                    def format_section(data: dict[str, str], as_json: bool = False) -> str:
                        if as_json:
                            return json.dumps(data, sort_keys=True)
                        return "\\n".join(f"{k} = {v}" for k, v in sorted(data.items()))
                """,
                "cfgkit/cli.py": """
                    import argparse
                    import sys
                    from pathlib import Path
                    from cfgkit.formatter import format_section
                    from cfgkit.merger import resolve_all
                    from cfgkit.parser import parse_ini


                    def main():
                        ap = argparse.ArgumentParser()
                        ap.add_argument("path")
                        ap.add_argument("--section", required=True)
                        ap.add_argument("--json", action="store_true", dest="as_json")
                        args = ap.parse_args()
                        try:
                            resolved = resolve_all(parse_ini(Path(args.path).read_text()))
                            if args.section not in resolved:
                                print(f"unknown section: {args.section}", file=sys.stderr)
                                sys.exit(1)
                            print(format_section(resolved[args.section], as_json=args.as_json))
                        except Exception as e:
                            print(f"error: {e}", file=sys.stderr)
                            sys.exit(1)


                    if __name__ == "__main__":
                        main()
                """,
                "tests/test_basic.py": """
                    import unittest
                    from cfgkit.parser import parse_ini
                    from cfgkit.merger import ConfigCycleError, resolve_all


                    class TestBasic(unittest.TestCase):
                        def test_quoted_hash(self):
                            s = parse_ini('[a]\\ncolor = "#123456" # comment\\n')
                            self.assertEqual(s["a"].values["color"], "#123456")

                        def test_multi_level_and_interp(self):
                            s = parse_ini('[a]\\nhost = "db"\\n[b : a]\\nport = 5432\\n[c : b]\\nurl = "${b.host}:${c.port}"\\n')
                            r = resolve_all(s)
                            self.assertEqual(r["c"]["url"], "db:5432")

                        def test_cycle(self):
                            s = parse_ini("[a : b]\\nx=1\\n[b : a]\\ny=2\\n")
                            with self.assertRaises(ConfigCycleError):
                                resolve_all(s)


                    if __name__ == "__main__":
                        unittest.main()
                """,
            },
        )
        return {}

    def prompt(self) -> str:
        return (
            "Read `README.md`, `cfgkit/*.py`, and `tests/test_basic.py`. Fix all bugs in `cfgkit/parser.py` "
            "and `cfgkit/merger.py` (quoted values preserving `#`/`=`/escapes, arbitrary-depth inheritance with "
            "cycle detection, recursive `${section.key}` interpolation with cycle & missing-key detection), "
            "and verify `python3 -m unittest discover -s tests` passes."
        )

    def grade(self, work: Path, meta: dict, env: dict) -> tuple[bool, str]:
        (work / "tests" / "test_hidden.py").write_text(CONFIG_HIDDEN_TEST)
        r = subprocess.run(
            [sys.executable, "-m", "unittest", "tests/test_hidden.py"], cwd=str(work), capture_output=True
        )
        return r.returncode == 0, f"hidden_unittest={r.returncode == 0}"

    def apply_reference_fix(self, work: Path):
        write_tree(
            work,
            {
                "cfgkit/parser.py": r"""
                    from __future__ import annotations
                    from dataclasses import dataclass, field


                    @dataclass
                    class RawSection:
                        name: str
                        parent: str | None = None
                        values: dict[str, str] = field(default_factory=dict)


                    def _parse_value(raw: str) -> str:
                        s = raw.strip()
                        if s.startswith('"'):
                            out = []
                            i = 1
                            while i < len(s):
                                ch = s[i]
                                if ch == "\\" and i + 1 < len(s):
                                    out.append(s[i + 1])
                                    i += 2
                                elif ch == '"':
                                    return "".join(out)
                                else:
                                    out.append(ch)
                                    i += 1
                            raise ValueError("unterminated quoted string")
                        return s.split("#", 1)[0].strip()


                    def parse_ini(text: str) -> dict[str, RawSection]:
                        sections: dict[str, RawSection] = {}
                        cur: RawSection | None = None
                        for raw_line in text.splitlines():
                            stripped = raw_line.strip()
                            if not stripped or stripped.startswith("#"):
                                continue
                            if stripped.startswith("["):
                                header_part = stripped.split("#", 1)[0].strip()
                                if header_part.endswith("]"):
                                    header = header_part[1:-1].strip()
                                    if ":" in header:
                                        name, parent = [p.strip() for p in header.split(":", 1)]
                                    else:
                                        name, parent = header, None
                                    cur = RawSection(name=name, parent=parent)
                                    sections[name] = cur
                                    continue
                            if "=" in raw_line and cur is not None:
                                k, v = raw_line.split("=", 1)
                                cur.values[k.strip()] = _parse_value(v)
                        return sections
                """,
                "cfgkit/merger.py": r"""
                    import re
                    from cfgkit.parser import RawSection

                    REF_RE = re.compile(r"\$\{([A-Za-z0-9_\-]+)\.([A-Za-z0-9_\-]+)\}")


                    class ConfigCycleError(ValueError):
                        pass


                    class ConfigKeyError(KeyError):
                        pass


                    def resolve_all(sections: dict[str, RawSection]) -> dict[str, dict[str, str]]:
                        merged: dict[str, dict[str, str]] = {}

                        def merge_sec(name: str, stack: set[str]) -> dict[str, str]:
                            if name in merged:
                                return merged[name]
                            if name in stack:
                                raise ConfigCycleError(f"section inheritance cycle at {name}")
                            if name not in sections:
                                raise ConfigKeyError(f"unknown section: {name}")
                            stack.add(name)
                            sec = sections[name]
                            vals = {}
                            if sec.parent is not None:
                                vals.update(merge_sec(sec.parent, stack))
                            vals.update(sec.values)
                            stack.remove(name)
                            merged[name] = vals
                            return vals

                        for name in sections:
                            merge_sec(name, set())

                        resolved: dict[str, dict[str, str]] = {name: {} for name in merged}

                        def resolve_key(sec: str, key: str, stack: set[tuple[str, str]]) -> str:
                            if key in resolved.get(sec, {}):
                                return resolved[sec][key]
                            if sec not in merged or key not in merged[sec]:
                                raise ConfigKeyError(f"missing {sec}.{key}")
                            node = (sec, key)
                            if node in stack:
                                raise ConfigCycleError(f"interpolation cycle at {sec}.{key}")
                            stack.add(node)
                            val = REF_RE.sub(lambda m: resolve_key(m.group(1), m.group(2), stack), merged[sec][key])
                            stack.remove(node)
                            resolved[sec][key] = val
                            return val

                        for sec, vals in merged.items():
                            for k in vals:
                                resolve_key(sec, k, set())
                        return resolved
                """,
            },
        )


TASK_REGISTRY = {
    t.name: t
    for t in (
        CherrinBugfixTask(),
        RustRinglogTask(),
        RustMiniExprTask(),
        PyDagSchedulerTask(),
        PyConfigCascadeTask(),
    )
}


def _sb_escape(path: str) -> str:
    return path.replace("\\", "\\\\").replace('"', '\\"')


def build_sandboxed_cmd(
    cmd: list[str],
    work: Path,
    shared_target: str,
    ro_files: list[str],
    sandbox: str,
) -> tuple[list[str], str, Path | None]:
    """Wrap `cmd` in an OS-kernel sandbox (macOS `sandbox-exec` or Linux `bwrap`).

    Guarantees:
      - Host filesystem is read-only; writes are allowed ONLY inside `work` and `shared_target`.
      - `REPO_ROOT` (including `src/`, `tests/`, `.git/`) is hidden from reads, exposing ONLY the
        explicit `ro_files` (cherrin binary, tokenizer, weights).
      - Network access is blocked.
    Returns `(wrapped_cmd, mode_label, optional_temp_profile_path)`.
    """
    if sandbox == "off":
        return cmd, "off", None

    work_real = os.path.realpath(str(work))
    target_real = os.path.realpath(shared_target)
    os.makedirs(target_real, exist_ok=True)
    tmp_dir = os.path.join(work_real, ".bench_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    repo_real = os.path.realpath(str(REPO_ROOT))
    # Collect both raw and real paths for read-only inputs (e.g. symlinked weights).
    allowed_ro: list[str] = []
    for f in ro_files:
        if not f:
            continue
        for p in (os.path.abspath(f), os.path.realpath(f)):
            if p not in allowed_ro and os.path.exists(p):
                allowed_ro.append(p)

    sysname = platform.system()
    if sysname == "Darwin":
        sb_bin = shutil.which("sandbox-exec")
        if not sb_bin:
            raise RuntimeError("sandbox=on requested on macOS, but `sandbox-exec` was not found (pass --sandbox off)")
        # Seatbelt profile: default allow for Mach/Metal/system libs, deny network, deny all writes
        # outside work/target/Metal cache (`../C`, NOT `../T`), and deny reading REPO_ROOT except explicit inputs.
        dar_cache = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(tempfile.gettempdir())), "C"))
        lines = [
            "(version 1)",
            "(allow default)",
            "(deny network*)",
            '(deny file-write* (subpath "/"))',
            f'(allow file-write* (subpath "{_sb_escape(work_real)}"))',
            f'(allow file-write* (subpath "{_sb_escape(target_real)}"))',
            '(allow file-write* (subpath "/dev"))',
            f'(allow file-write* (subpath "{_sb_escape(dar_cache)}"))',
            f'(deny file-read-data (subpath "{_sb_escape(repo_real)}"))',
        ]
        for p in allowed_ro:
            lines.append(f'(allow file-read-data (literal "{_sb_escape(p)}"))')
        prof_fd, prof_path = tempfile.mkstemp(prefix="cherrin_sb_", suffix=".sb")
        with os.fdopen(prof_fd, "w") as f:
            f.write("\n".join(lines) + "\n")
        return [sb_bin, "-f", prof_path, *cmd], "sandbox-exec", Path(prof_path)

    if sysname == "Linux":
        bwrap = shutil.which("bwrap")
        if not bwrap:
            raise RuntimeError(
                "sandbox=on requested on Linux, but `bwrap` (bubblewrap) was not found "
                "(install bubblewrap or pass --sandbox off)"
            )
        wrapped = [
            bwrap,
            "--ro-bind", "/", "/",
            "--dev-bind", "/dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
            "--tmpfs", repo_real,
            "--unshare-net",
            "--die-with-parent",
            "--bind", work_real, work_real,
            "--bind", target_real, target_real,
        ]
        # Expose explicit read-only inputs (binary, tokenizer, weights), even if they live under REPO_ROOT.
        for p in allowed_ro:
            wrapped += ["--ro-bind", p, p]
        wrapped += ["--", *cmd]
        return wrapped, "bwrap", None

    raise RuntimeError(f"sandbox=on is unsupported on {sysname} (pass --sandbox off)")


def extract_agent_commands(output: str) -> list[str]:
    """Extract shell commands logged by `cherrin agent` for auditability."""
    cmds = []
    for line in output.splitlines():
        s = line.strip()
        if s.startswith("$ "):
            cmds.append(s[2:].strip())
    return cmds


def run_agent_task(
    task: AgentTask,
    label: str,
    weights: str,
    binary: str,
    tokenizer: str,
    kv_bits: int,
    draft: str,
    sandbox: str = "on",
    max_steps_override: int | None = None,
    timeout_s: int = 600,
    kv_codec: str | None = None,
    agent_temperature: float = 0.0,
):
    steps_cap = max_steps_override if max_steps_override is not None else task.max_steps
    print(f"\n--- [{label}] Task `{task.name}` ({task.summary}) [sandbox={sandbox}, steps={steps_cap}] ---", flush=True)
    work = Path(tempfile.mkdtemp(prefix=f"cherrin_agent_{label}_{task.name}_"))
    shared_target = os.path.join(tempfile.gettempdir(), f"cherrin_bench_target_{task.name}")
    os.makedirs(shared_target, exist_ok=True)
    env = cargo_env(shared_target)
    bench_tmp = work / ".bench_tmp"
    bench_tmp.mkdir(exist_ok=True)
    env["TMPDIR"] = str(bench_tmp)
    env["CUDA_CACHE_PATH"] = str(bench_tmp / "cuda_cache")
    prof_path: Path | None = None
    try:
        meta = task.setup(work)
        git_single_commit(str(work))

        # Warm build cache for Rust tasks so compile time doesn't skew agent wall-clock time.
        if (work / "Cargo.toml").is_file():
            subprocess.run(["cargo", "test", "--no-run"], cwd=str(work), env=env, capture_output=True)

        kv_flags = ["--kv-codec", kv_codec] if kv_codec else ["--kv-bits", str(kv_bits)]
        raw_cmd = [
            binary, "--no-auto", "--model", weights, "--tokenizer", tokenizer, "--draft", draft,
            *kv_flags, "agent", "--dir", str(work), "--context", "65536",
            "--effort", "medium", "--temperature", str(agent_temperature), "--seed", "0",
            "--steps", str(steps_cap), "--timeout", "90",
            task.prompt(),
        ]
        ro_inputs = [binary, tokenizer, weights]
        if kv_codec and os.path.exists(kv_codec):
            ro_inputs.append(kv_codec)
        if draft not in ("off", "on", "auto", "none") and os.path.exists(draft):
            ro_inputs.append(draft)
        cmd, sb_mode, prof_path = build_sandboxed_cmd(
            raw_cmd, work, shared_target, ro_inputs, sandbox
        )

        t0 = time.time()
        try:
            run = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            exit_code = run.returncode
            combined_out = (run.stdout or "") + "\n" + (run.stderr or "")
            tail_err = (run.stderr or "")[-400:]
        except subprocess.TimeoutExpired as e:
            exit_code = -1
            combined_out = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")) + "\n" + (
                (e.stderr or b"").decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            )
            tail_err = f"timed out after {timeout_s}s"
        elapsed = round(time.time() - t0, 1)

        cmds = extract_agent_commands(combined_out)
        diff_stat = subprocess.run(
            ["git", "diff", "--stat"], cwd=str(work), text=True, capture_output=True
        ).stdout.strip()
        passed, detail = task.grade(work, meta, env)
        turns = 0
        new_prompt_tok = 0
        gen_tok = 0
        peak_ctx = 0
        for m in re.finditer(
            r"\[turn: prompt=(\d+) \((\d+) cached, (\d+) new\), generated=(\d+)\]",
            combined_out,
        ):
            turns += 1
            peak_ctx = max(peak_ctx, int(m.group(1)))
            new_prompt_tok += int(m.group(3))
            gen_tok += int(m.group(4))
        total_tok = new_prompt_tok + gen_tok
        print(
            f"  [{label} {task.name}] passed={passed} ({detail}) sandbox={sb_mode} "
            f"cmds={len(cmds)} turns={turns} tok={total_tok} (in={new_prompt_tok} out={gen_tok} peak={peak_ctx}) "
            f"time={elapsed}s exit={exit_code}",
            flush=True,
        )
        if diff_stat:
            print(f"    diff: {diff_stat.splitlines()[-1]}", flush=True)
        if not passed and tail_err:
            print(f"    tail stderr: {tail_err.strip()[:300]}", flush=True)
        return {
            "task": task.name,
            "passed": passed,
            "detail": detail,
            "sandbox": sb_mode,
            "commands": cmds,
            "turns": turns,
            "new_prompt_tokens": new_prompt_tok,
            "generated_tokens": gen_tok,
            "total_tokens": total_tok,
            "peak_context": peak_ctx,
            "diff_stat": diff_stat,
            "elapsed_s": elapsed,
            "exit": exit_code,
        }
    finally:
        if prof_path is not None:
            prof_path.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)


def verify_sandbox_selftest(sandbox: str) -> bool:
    """Verify kernel sandbox blocks reading REPO_ROOT/src and writing to host $HOME or host /tmp."""
    if sandbox == "off":
        print("  [SKIP] sandbox-isolation  | --sandbox off")
        return True
    work = Path(tempfile.mkdtemp(prefix="cherrin_sb_test_"))
    shared_target = os.path.join(tempfile.gettempdir(), "cherrin_bench_target_sbtest")
    outside_probe = Path(tempfile.gettempdir()) / f"cherrin_sb_escape_{os.getpid()}.txt"
    home_probe = Path.home() / f".cherrin_sb_escape_{os.getpid()}.tmp"
    outside_probe.unlink(missing_ok=True)
    home_probe.unlink(missing_ok=True)
    secret_src = str((REPO_ROOT / "src" / "engram.rs").resolve())
    prof_path: Path | None = None
    try:
        py_check = (
            "import json, pathlib; "
            f"w = pathlib.Path({str(work)!r}) / 'ok.txt'; "
            "w.write_text('ok'); can_write_work = (w.read_text() == 'ok'); "
            f"hp = pathlib.Path({str(home_probe)!r}); "
            "can_write_home = False\n"
            "try:\n hp.write_text('bad'); can_write_home = True\n"
            "except Exception:\n can_write_home = False\n"
            f"op = pathlib.Path({str(outside_probe)!r})\n"
            "try:\n op.write_text('bad')\n"
            "except Exception:\n pass\n"
            f"src = pathlib.Path({secret_src!r}); "
            "can_read_repo = False\n"
            "try:\n can_read_repo = len(src.read_text()) > 0\n"
            "except Exception:\n can_read_repo = False\n"
            "print(json.dumps({'can_write_work': can_write_work, 'can_write_home': can_write_home, 'can_read_repo': can_read_repo}))"
        )
        cmd, sb_mode, prof_path = build_sandboxed_cmd(
            [sys.executable, "-c", py_check], work, shared_target, [], sandbox
        )
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if r.returncode != 0:
            print(f"  [FAIL] sandbox-isolation  | mode={sb_mode} rc={r.returncode} err={r.stderr.strip()[:200]}")
            return False
        res = json.loads(r.stdout.strip())
        leaked_host_tmp = outside_probe.exists() or home_probe.exists()
        ok = res["can_write_work"] and (not res["can_write_home"]) and (not leaked_host_tmp) and (not res["can_read_repo"])
        status = "PASS" if ok else "FAIL"
        print(
            f"  [{status}] sandbox-isolation  | mode={sb_mode} write_work={res['can_write_work']} "
            f"write_home={res['can_write_home']} host_leak={leaked_host_tmp} read_repo_src={res['can_read_repo']}"
        )
        return ok
    finally:
        if prof_path is not None:
            prof_path.unlink(missing_ok=True)
        outside_probe.unlink(missing_ok=True)
        home_probe.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)


def run_selftest(task_names: list[str], sandbox: str) -> int:
    print("Running offline benchmark harness self-test (sandbox + fail-before-fix & pass-after-reference-fix)...")
    all_ok = verify_sandbox_selftest(sandbox)
    for name in task_names:
        task = TASK_REGISTRY[name]
        work = Path(tempfile.mkdtemp(prefix=f"cherrin_selftest_{name}_"))
        shared_target = os.path.join(tempfile.gettempdir(), f"cherrin_bench_target_{name}")
        env = cargo_env(shared_target)
        try:
            meta = task.setup(work)
            git_single_commit(str(work))
            pre_ok, pre_detail = task.grade(work, meta, env)
            task.apply_reference_fix(work)
            post_ok, post_detail = task.grade(work, meta, env)
            ok = (not pre_ok) and post_ok
            all_ok = all_ok and ok
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] {name:18s} | before_fix={pre_ok} ({pre_detail}) -> after_fix={post_ok} ({post_detail})")
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return 0 if all_ok else 1


def print_markdown_summary(summary: dict, task_names: list[str], ran_a: bool, ran_b: bool):
    print("\n================ BENCHMARK SCORECARD ================")
    headers = ["Model"]
    if ran_a:
        headers += ["64K Tools", "128K Tools", "206K Tools"]
    if ran_b:
        headers += [f"{t}" for t in task_names] + ["Agent Score", "Total Tok (Gen)", "Total Time"]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for label, res in summary.items():
        row = [label]
        if ran_a:
            by_tag = {r["tag"]: r for r in (res.get("longctx_tools") or [])}
            for tag in ("64K", "128K", "206K"):
                r = by_tag.get(tag)
                row.append(f"{r['fact_hits']} ({r['elapsed_s']}s)" if r else "-")
        if ran_b:
            by_task = {r["task"]: r for r in (res.get("agent_tasks") or [])}
            passed = 0
            sum_tok = 0
            sum_gen = 0
            sum_time = 0.0
            for t in task_names:
                r = by_task.get(t)
                if r:
                    passed += int(r["passed"])
                    sum_tok += int(r.get("total_tokens", 0))
                    sum_gen += int(r.get("generated_tokens", 0))
                    sum_time += float(r["elapsed_s"])
                    tok_s = f", {r['total_tokens']}t" if r.get("total_tokens") else ""
                    row.append(f"{'PASS' if r['passed'] else 'FAIL'} ({r['elapsed_s']}s{tok_s})")
                else:
                    row.append("-")
            row.append(f"**{passed}/{len(task_names)}**")
            row.append(f"{sum_tok:,} ({sum_gen:,})")
            row.append(f"{sum_time:.1f}s")
        print("| " + " | ".join(row) + " |")


def main():
    ap = argparse.ArgumentParser(description="Reproducible long-context & agentic coding benchmark for Cherrin")
    ap.add_argument(
        "--models", nargs="+",
        help="Model specs: either known names (`cherrin-a1`, `neutrino-2`, `majorana-1`) or `label=/path/to/weights`",
    )
    ap.add_argument("--bin", default=default_binary(), help="Path to cherrin release binary")
    ap.add_argument("--tokenizer", default=default_tokenizer(), help="Path to tokenizer.json")
    ap.add_argument("--kv-bits", type=int, default=8, choices=[4, 8, 16], help="KV cache precision (default: 8)")
    ap.add_argument("--kv-codec", default=None, help="Optional CHRKVC1 KV codec file (overrides --kv-bits)")
    ap.add_argument("--agent-temperature", type=float, default=0.0, help="Part B agent temperature (default: 0.0 greedy)")
    ap.add_argument("--draft", default="off", help="Draft mode passed to --draft (default: off)")
    ap.add_argument("--port", type=int, default=18195, help="Local port for Part A cherrin serve")
    ap.add_argument("--part", choices=["both", "a", "b"], default="both", help="Which benchmark parts to run")
    ap.add_argument(
        "--tasks", nargs="+", choices=list(ALL_TASKS), default=list(ALL_TASKS),
        help="Subset of Part B agentic coding tasks to run (default: all 5)",
    )
    ap.add_argument("--seed", type=int, default=20261227, help="RNG seed for synthetic Part A corpus")
    ap.add_argument("--corpus", default=None, help="Optional external text corpus for Part A")
    ap.add_argument("--spec", default=None, help="Optional JSON needle spec matching --corpus")
    ap.add_argument(
        "--sandbox", choices=["on", "off"], default="on",
        help="Run Part B agents in an OS kernel sandbox (`sandbox-exec` on macOS, `bwrap` on Linux; default: on)",
    )
    ap.add_argument("--max-steps", type=int, default=None, help="Override per-task agent step cap (default: 48-64)")
    ap.add_argument("--json-out", default=None, help="Optional path to write full JSON results")
    ap.add_argument("--list-tasks", action="store_true", help="List available Part B agentic tasks and exit")
    ap.add_argument("--selftest", action="store_true", help="Verify sandbox + all Part B task harnesses offline and exit")
    args = ap.parse_args()

    if args.list_tasks:
        for name in ALL_TASKS:
            t = TASK_REGISTRY[name]
            print(f"  {t.name:18s}  {t.summary}")
        return

    if args.selftest:
        sys.exit(run_selftest(args.tasks, args.sandbox))

    if not args.models:
        ap.error("--models is required (or pass --list-tasks / --selftest)")
    if not Path(args.bin).is_file():
        sys.exit(f"error: cherrin binary not found at {args.bin} (build with `cargo build --release`)")
    if not Path(args.tokenizer).is_file():
        sys.exit(f"error: tokenizer not found at {args.tokenizer}")

    resolved_models = [resolve_model_arg(m) for m in args.models]
    cases = None
    if args.part in ("both", "a"):
        if args.corpus:
            if not args.spec:
                sys.exit("error: --corpus requires --spec")
            cases = load_external_cases(args.corpus, args.spec)
        else:
            cases = build_synthetic_spec_cases(args.seed)

    summary = {}
    for label, path in resolved_models:
        a = (
            run_longctx_tool_suite(
                label, path, args.bin, args.tokenizer, args.port, args.kv_bits, args.draft, cases, args.kv_codec
            )
            if args.part in ("both", "a")
            else None
        )
        b = (
            [
                run_agent_task(
                    TASK_REGISTRY[t], label, path, args.bin, args.tokenizer, args.kv_bits, args.draft,
                    args.sandbox, args.max_steps, kv_codec=args.kv_codec,
                    agent_temperature=args.agent_temperature,
                )
                for t in args.tasks
            ]
            if args.part in ("both", "b")
            else None
        )
        summary[label] = {"longctx_tools": a, "agent_tasks": b}

    print_markdown_summary(summary, args.tasks, args.part in ("both", "a"), args.part in ("both", "b"))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nWrote JSON results to {args.json_out}")
    print("\n================ RAW JSON SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
