#!/usr/bin/env python3
"""Reproducible CHRKVC1 cross-layer int4 KV codec benchmark (needles + memory + speed).

Compares `--kv-bits 8` against `--kv-codec <FILE>` on a deterministic multi-needle
long-context prompt synthesized from files already in this repository, reporting:
  - exact verbatim retrieval of 6 archival needle substrings across the prompt
  - peak process RSS (macOS / Linux) and GPU VRAM via nvidia-smi (when available)
  - prompt prefill throughput (tok/s) and decode throughput (tok/s)

Examples:
  # macOS (Apple Silicon Metal): compare K8/V8 vs CHRKVC1 at 32K and 256K
  python3 tools/bench_kv_codec.py --codec cherrin-kv3k.codec --target-chars 45000

  # NVIDIA CUDA 12 GB GPU: compare K8/V8 (64K) vs CHRKVC1 (64K & 256K) on ~59K prompt
  python3 tools/bench_kv_codec.py --codec cherrin-kv3k.codec --target-chars 162000 --modes k8v8:65536,codec:65536,codec:262144
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

NEEDLES = [
    (
        0.10,
        "\n\n[ARCHIVAL RECORD ALPHA-77]: Station Kestrel-9 operates on 418.725 MHz "
        "with token QUARTZ-9418-DELTA.\n\n",
    ),
    (
        0.50,
        "\n\n[ARCHIVAL RECORD BETA-33]: Engineer Marisol Vance scheduled the test "
        "for 14 October 2029 at facility ORBIT-602-B.\n\n",
    ),
    (
        0.85,
        "\n\n[ARCHIVAL RECORD GAMMA-91]: Backup checksum salt is 0x7F3A9C21 and "
        "audit log is /var/spool/helios-v4.log.\n\n",
    ),
]

EXPECTED_SUBSTRINGS = [
    "418.725",
    "QUARTZ-9418-DELTA",
    "14 October 2029",
    "ORBIT-602-B",
    "0x7F3A9C21",
    "/var/spool/helios-v4.log",
]

QUESTION = (
    "\n\nQuestion: From the three ARCHIVAL RECORD entries above, list verbatim: "
    "(1) Station Kestrel-9 frequency and token, "
    "(2) Marisol Vance date and facility code, "
    "(3) checksum salt and audit log path. Answer concisely."
)


def build_prompt(repo_root: Path, target_chars: int) -> str:
    sources = ["README.md", "docs/FORMAT.md", "src/model.rs", "src/chat.rs", "src/kv_codec.rs"]
    chunks: list[str] = []
    for rel in sources:
        p = repo_root / rel
        if p.exists():
            chunks.append(f"=== {rel} ===\n" + p.read_text(encoding="utf-8", errors="replace"))
    if not chunks:
        raise SystemExit(f"no source files found under {repo_root} to build haystack")
    base = "\n\n".join(chunks)
    parts: list[str] = []
    sec = 0
    total = 0
    while total < target_chars:
        slice_len = min(18000, len(base))
        block = f"--- SECTION {sec:03d} ---\n" + base[:slice_len]
        parts.append(block)
        total += len(block) + 1
        sec += 1
    filler = "\n".join(parts)[:target_chars]
    n = len(filler)
    p1, p2, p3 = int(n * NEEDLES[0][0]), int(n * NEEDLES[1][0]), int(n * NEEDLES[2][0])
    doc = (
        filler[:p1]
        + NEEDLES[0][1]
        + filler[p1:p2]
        + NEEDLES[1][1]
        + filler[p2:p3]
        + NEEDLES[2][1]
        + filler[p3:]
    )
    return doc + QUESTION


def query_gpu_vram_mib(cuda_device: str | None) -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"]
    if cuda_device is not None:
        cmd.extend(["-i", cuda_device.split(",")[0]])
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip().splitlines()
        return out[0].strip() if out else None
    except Exception:
        return None


def query_rss_mib(pid: int) -> float | None:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) / 1024.0
    except Exception:
        return None


def parse_modes(spec: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        kind, ctx_s = item.split(":", 1)
        if kind not in ("k8v8", "k16v16", "k4v4", "codec"):
            raise SystemExit(f"unknown mode '{kind}' (expected k8v8, k16v16, k4v4, or codec)")
        out.append((kind, int(ctx_s)))
    return out


def run_one(
    binary: Path,
    model: str | None,
    codec: str | None,
    kind: str,
    ctx: int,
    port: int,
    prompt: str,
    max_tokens: int,
    timeout: int,
    cuda_device: str | None,
    kv_recent: int | None = None,
) -> dict:
    cmd = [
        str(binary),
        "serve",
        "--draft",
        "off",
        "--context",
        str(ctx),
        "--slots",
        "1",
        "--port",
        str(port),
    ]
    if model:
        cmd.extend(["--model", model])
    if kind == "k8v8":
        cmd.extend(["--kv-bits", "8"])
    elif kind == "k16v16":
        cmd.extend(["--kv-bits", "16"])
    elif kind == "k4v4":
        cmd.extend(["--kv-bits", "4"])
        if kv_recent is not None:
            cmd.extend(["--kv-recent", str(kv_recent)])
    elif kind == "codec":
        if not codec:
            raise SystemExit("--codec <FILE> is required for 'codec' mode")
        cmd.extend(["--kv-codec", codec])
        if kv_recent is not None:
            cmd.extend(["--kv-recent", str(kv_recent)])

    env = os.environ.copy()
    if cuda_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_device

    log_fd, log_path = tempfile.mkstemp(prefix=f"cherrin_kvc_{kind}_{ctx}_", suffix=".log")
    os.close(log_fd)
    label = f"{kind}_{ctx // 1024}k"
    with open(log_path, "w") as log_f:
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        healthy = False
        for _ in range(180):
            if proc.poll() is not None:
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()
                healthy = True
                break
            except Exception:
                time.sleep(0.5)
        if not healthy:
            tail = Path(log_path).read_text(errors="replace")[-1200:]
            raise RuntimeError(f"server failed to start for {label}:\n{tail}")

        vram_before = query_gpu_vram_mib(cuda_device)
        body = json.dumps(
            {
                "model": "cherrin",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
        ).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
        wall_s = time.monotonic() - t0
        rss_mib = query_rss_mib(proc.pid)
        vram_after = query_gpu_vram_mib(cuda_device)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    log_text = Path(log_path).read_text(errors="replace")
    Path(log_path).unlink(missing_ok=True)
    summary_line = ""
    for line in log_text.splitlines():
        if "read in " in line:
            summary_line = line.strip()

    msg = data["choices"][0]["message"]
    combined = (msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")
    hits = [s for s in EXPECTED_SUBSTRINGS if s in combined]
    usage = data["usage"]
    return {
        "label": label,
        "kind": kind,
        "context": ctx,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "wall_s": round(wall_s, 2),
        "rss_mib": round(rss_mib, 1) if rss_mib is not None else None,
        "vram": vram_after or vram_before,
        "needles_hit": len(hits),
        "needles_total": len(EXPECTED_SUBSTRINGS),
        "summary": summary_line,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Benchmark CHRKVC1 KV codec vs K8/V8 (needles, memory, speed)")
    ap.add_argument("--binary", default=str(repo_root / "target/release/cherrin"), help="Path to cherrin binary")
    ap.add_argument("--model", default=None, help="Optional path to model weights (defaults to cherrin auto-detect)")
    ap.add_argument("--codec", default=None, help="Path to .codec (CHRKVC1) file")
    ap.add_argument("--kv-recent", type=int, default=None, help="Optional --kv-recent override (128..=512) for k4v4/codec")
    ap.add_argument("--target-chars", type=int, default=45000, help="Approx haystack prompt size in chars (~45K ≈ 16K tok, ~162K ≈ 59K tok)")
    ap.add_argument(
        "--modes",
        default="k8v8:32768,codec:32768,codec:262144",
        help="Comma-separated list of <k8v8|k16v16|codec>:<context>",
    )
    ap.add_argument("--max-tokens", type=int, default=220, help="Completion token cap per run")
    ap.add_argument("--timeout", type=int, default=900, help="Per-run HTTP timeout in seconds")
    ap.add_argument("--port-base", type=int, default=18750, help="Starting localhost port for temporary server runs")
    ap.add_argument("--cuda-device", default=None, help="Optional CUDA_VISIBLE_DEVICES value")
    ap.add_argument("--json-out", default=None, help="Optional path to write JSON results")
    args = ap.parse_args()

    binary = Path(args.binary)
    if not binary.exists():
        raise SystemExit(f"cherrin binary not found at {binary}; build with `cargo build --release` first")

    prompt = build_prompt(repo_root, args.target_chars)
    modes = parse_modes(args.modes)
    print(f"Host: {platform.system()} {platform.machine()} | Prompt: {len(prompt):,} chars | Modes: {args.modes}", flush=True)

    results = []
    for idx, (kind, ctx) in enumerate(modes):
        r = run_one(
            binary=binary,
            model=args.model,
            codec=args.codec,
            kind=kind,
            ctx=ctx,
            port=args.port_base + idx,
            prompt=prompt,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            cuda_device=args.cuda_device,
            kv_recent=args.kv_recent,
        )
        results.append(r)
        mem = r["vram"] if r["vram"] else (f"{r['rss_mib']:.0f} MiB RSS" if r["rss_mib"] is not None else "n/a")
        print(
            f"=== {r['label']:14s} | ctx={r['context']:6d} | mem={mem:14s} "
            f"| prompt={r['prompt_tokens']} reply={r['completion_tokens']} "
            f"| wall={r['wall_s']:6.1f}s | needles={r['needles_hit']}/{r['needles_total']} ===",
            flush=True,
        )
        if r["summary"]:
            print("  " + r["summary"], flush=True)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2) + "\n")

    failed = [r["label"] for r in results if r["needles_hit"] < r["needles_total"]]
    if failed:
        sys.exit(f"needle retrieval failed for: {', '.join(failed)}")


if __name__ == "__main__":
    main()
