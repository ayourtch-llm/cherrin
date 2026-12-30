#!/usr/bin/env python3
"""Clean-room offline calibrator for CHRKVC1 (v1 monolithic & v2 per-KV-head) int4 KV codecs.

Reads one or more exact FP16 (`--kv-bits 16`) saved sessions (`CHERSES1`) captured with:
    cherrin read --kv-bits 16 --save calib.session corpus.txt

Supported formats (same container magic `CHRKVC1`, loaded seamlessly by `--kv-codec`):
  - `--version 2` (default, recommended): Per-KV-head separate K/V cross-layer PCA +
    orthogonal rotation + dynamic per-token-per-head FP16 scale symmetric int4 + ridge
    decoder. Cuts attention FLOPs ~11x and codec weights ~11x (~10.6 MB) vs v1 while
    matching/beating v1 fidelity and recovering K8/V8-class prefill & decode speeds.
    Default ranks: `--ranks-k 128,160,160,128 --ranks-v 128,192,192,128` (4.88 KB/tok,
    1.22 GB @ 256K). Works in pure NumPy (no PyTorch required).
  - `--version 1`: Monolithic 4-group joint `[K; V]` static symmetric int4 (3.00 KB/tok,
    `--ranks 1024,2048,2048,1024`, ~117.5 MB weights). Uses PyTorch when available.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time

import numpy as np

try:
    import torch
except ImportError:
    torch = None

MAGIC = b"CHRKVC1\0"
GROUPS = [
    ("L05", [5]),
    ("L11", [11, 23, 35]),
    ("L17", [17, 29, 41]),
    ("L23", [47]),
]
FULL_RUNS = [5, 11, 17, 23, 29, 35, 41, 47]
KV_HEADS = 8
HEAD_DIM = 128
KV_DIM = KV_HEADS * HEAD_DIM


def load_cherses1_full_kv(path: str, sinks: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"CHERSES1":
            raise ValueError(f"{path}: expected CHERSES1 (--kv-bits 16) session, got {magic!r}")
        _fp, pos, win = struct.unpack("<QQQ", f.read(24))
        if pos <= sinks + 64:
            raise ValueError(f"{path}: session too short (pos={pos}, sinks={sinks})")
        run_order = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
        hist_bytes = 3 * (1024 + 1024 + 2304 + 2304) * 4
        ks, vs = [], []
        for layer in run_order:
            f.seek(hist_bytes, 1)
            is_full = (layer % 6 == 5)
            kept = pos if is_full else min(pos, win)
            if is_full:
                k = np.frombuffer(f.read(kept * KV_DIM * 2), dtype=np.float16).reshape(kept, KV_DIM)[sinks:].copy()
                v = np.frombuffer(f.read(kept * KV_DIM * 2), dtype=np.float16).reshape(kept, KV_DIM)[sinks:].copy()
                ks.append(k)
                vs.append(v)
            else:
                f.seek(kept * KV_DIM * 4, 1)
        return ks, vs


def fwht_matrix(n: int) -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(float(n))


def ortho_rot(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((d, d)).astype(np.float32))
    q *= np.sign(np.diag(r))
    return q


def dyn_int4_quant_np(Z: np.ndarray) -> np.ndarray:
    # Exact match to runtime GPU dynamic FP16 scale symmetric half-integer int4 {-7.5..+7.5}.
    s = np.maximum(np.abs(Z).max(axis=1, keepdims=True) / 7.5, 1e-8).astype(np.float16).astype(np.float32)
    q = np.clip(np.round(Z / s + 7.5), 0.0, 15.0) - 7.5
    return q * s


def cos_mean_np(a: np.ndarray, b: np.ndarray) -> float:
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8
    return float((num / den).mean())


def write_chrkvc(
    out_path: str,
    version: int,
    sinks: int,
    recent: int,
    group_specs: list[dict],
    items: list[tuple],
    meta: dict,
):
    align64 = lambda x: (x + 63) & ~63
    header_end = 16 + 4096
    while True:
        off = align64(header_end)
        entries = []
        for name, dt, shape, raw in items:
            entries.append({"name": name, "offset": off, "nbytes": len(raw), "dtype": dt, "shape": shape})
            off = align64(off + len(raw))
        hdr = json.dumps(
            {
                "format": "chrkvc1",
                "version": version,
                "sinks": sinks,
                "recent": recent,
                "groups": group_specs,
                "meta": meta,
                "entries": entries,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        if 16 + len(hdr) <= header_end:
            hdr = hdr + b" " * (header_end - 16 - len(hdr))
            break
        header_end = align64(16 + len(hdr) + 4096)

    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        for (_, _, _, raw), ent in zip(items, entries):
            cur = f.tell()
            if ent["offset"] > cur:
                f.write(b"\x00" * (ent["offset"] - cur))
            f.write(raw)
    os.replace(tmp, out_path)


def calibrate_v2(args, Ks: list[np.ndarray], Vs: list[np.ndarray], t0: float):
    ranks_k = [int(x) for x in args.ranks_k.split(",")]
    ranks_v = [int(x) for x in args.ranks_v.split(",")]
    if len(ranks_k) != 4 or any(r <= 0 or r > 256 or r % 32 != 0 for r in ranks_k):
        raise SystemExit("--ranks-k must be 4 multiples of 32 in 32..=256 (e.g. 128,160,160,128)")
    if len(ranks_v) != 4 or any(r <= 0 or r > 256 or r % 32 != 0 for r in ranks_v):
        raise SystemExit("--ranks-v must be 4 multiples of 32 in 32..=256 (e.g. 128,192,192,128)")

    N_tot = Ks[0].shape[0]
    N_val = min(2048, max(256, N_tot // 10))
    N_tr = N_tot - N_val
    if args.max_train_tokens and N_tr > args.max_train_tokens:
        rng_sub = np.random.default_rng(args.seed)
        tr_idx = np.sort(rng_sub.choice(N_tr, size=args.max_train_tokens, replace=False))
    else:
        tr_idx = np.arange(N_tr)
    val_idx = np.arange(N_tr, N_tot)
    print(
        f"Calibrating CHRKVC1 v2 (per-KV-head separate K/V dynamic-int4): "
        f"train={len(tr_idx):,}, val={len(val_idx):,}",
        flush=True,
    )

    items: list[tuple] = []
    group_specs: list[dict] = []
    k_cos_all, v_cos_all = [], []
    H128 = fwht_matrix(HEAD_DIM)

    def add_arr(name: str, arr: np.ndarray):
        arr = np.ascontiguousarray(arr)
        dt = "<f2" if arr.dtype == np.float16 else "<f4"
        items.append((name, dt, list(arr.shape), arr.astype(dt).tobytes()))

    for g, (((gname, gruns), rk), rv) in enumerate(zip(zip(GROUPS, ranks_k), ranks_v)):
        fidxs = [FULL_RUNS.index(r) for r in gruns]
        m = len(fidxs)
        head_in = m * HEAD_DIM

        enc_k_all = np.zeros((KV_HEADS, rk, head_in), dtype=np.float16)
        enc_k_bias = np.zeros((KV_HEADS, rk), dtype=np.float32)
        enc_v_all = np.zeros((KV_HEADS, rv, head_in), dtype=np.float16)
        enc_v_bias = np.zeros((KV_HEADS, rv), dtype=np.float32)

        wk_runs = [np.zeros((KV_HEADS, HEAD_DIM, rk), dtype=np.float16) for _ in range(m)]
        wv_runs = [np.zeros((KV_HEADS, HEAD_DIM, rv), dtype=np.float16) for _ in range(m)]
        muk_runs = [np.zeros((KV_HEADS, HEAD_DIM), dtype=np.float32) for _ in range(m)]
        muv_runs = [np.zeros((KV_HEADS, HEAD_DIM), dtype=np.float32) for _ in range(m)]

        kc_g, vc_g = [], []
        for h in range(KV_HEADS):
            for kind, arrs, rank, enc_dst, bias_dst, w_runs, mu_runs, cos_g, cos_all in [
                ("K", Ks, rk, enc_k_all, enc_k_bias, wk_runs, muk_runs, kc_g, k_cos_all),
                ("V", Vs, rv, enc_v_all, enc_v_bias, wv_runs, muv_runs, vc_g, v_cos_all),
            ]:
                X = np.concatenate(
                    [arrs[fi][:, h * HEAD_DIM : (h + 1) * HEAD_DIM].astype(np.float32) for fi in fidxs],
                    axis=1,
                )
                X_tr, X_va = X[tr_idx], X[val_idx]
                mu = X_tr.mean(axis=0)  # [head_in]
                Xc_tr = X_tr - mu
                Xc_va = X_va - mu

                if m == 1 and rank == HEAD_DIM:
                    # Single-run exact orthogonal randomized Hadamard rotation preserves 100% of variance.
                    rng_h = np.random.default_rng(args.seed + g * 100 + h + (0 if kind == "K" else 1000))
                    signs = rng_h.choice([-1.0, 1.0], size=HEAD_DIM).astype(np.float32)
                    P = signs[:, None] * H128  # [128, 128] orthogonal
                else:
                    cov = (Xc_tr.T @ Xc_tr) / float(len(Xc_tr))
                    evals, evecs = np.linalg.eigh(cov)
                    U = evecs[:, np.argsort(evals)[::-1][:rank]]  # [head_in, rank]
                    R = ortho_rot(rank, seed=args.seed + g * 100 + h + (0 if kind == "K" else 1000))
                    P = U @ R  # [head_in, rank]

                # Match runtime FP16 encoder weights exactly before ridge decoder solve.
                E_f16 = P.T.astype(np.float16)  # [rank, head_in]
                E_sim = E_f16.astype(np.float32)
                bias_sim = -(E_sim @ mu).astype(np.float32)

                Z_tr = X_tr @ E_sim.T + bias_sim
                Z_va = X_va @ E_sim.T + bias_sim
                Zq_tr = dyn_int4_quant_np(Z_tr)
                Zq_va = dyn_int4_quant_np(Z_va)

                gram = Zq_tr.T @ Zq_tr
                gram[np.diag_indices(rank)] += args.ridge * (float(np.trace(gram)) / float(rank) + 1e-6)
                W_dec = np.linalg.solve(gram, Zq_tr.T @ Xc_tr)  # [rank, head_in]
                W_dec_f16 = W_dec.T.astype(np.float16)  # [head_in, rank]
                W_dec_sim = W_dec_f16.astype(np.float32)

                X_hat_va = Zq_va @ W_dec_sim.T + mu
                enc_dst[h] = E_f16
                bias_dst[h] = bias_sim
                for j in range(m):
                    s = j * HEAD_DIM
                    w_runs[j][h] = W_dec_f16[s : s + HEAD_DIM]
                    mu_runs[j][h] = mu[s : s + HEAD_DIM]
                    c = cos_mean_np(X_va[:, s : s + HEAD_DIM], X_hat_va[:, s : s + HEAD_DIM])
                    cos_g.append(c)
                    cos_all.append(c)

        add_arr(f"g{g}.enc_k", enc_k_all)
        add_arr(f"g{g}.enc_k_bias", enc_k_bias)
        add_arr(f"g{g}.enc_v", enc_v_all)
        add_arr(f"g{g}.enc_v_bias", enc_v_bias)
        for j, run in enumerate(gruns):
            add_arr(f"r{run:02d}.wk", wk_runs[j])
            add_arr(f"r{run:02d}.wv", wv_runs[j])
            add_arr(f"r{run:02d}.mu_k", muk_runs[j].reshape(KV_DIM))
            add_arr(f"r{run:02d}.mu_v", muv_runs[j].reshape(KV_DIM))

        bpt_g = KV_HEADS * (rk // 2 + rv // 2 + 4)
        group_specs.append({"name": gname, "runs": gruns, "rank_k": rk, "rank_v": rv})
        print(
            f"  Group {g} ({gname}, runs={gruns}, per-head rK={rk:3d} rV={rv:3d}, {bpt_g:4d} B/tok): "
            f"val K_cos={np.mean(kc_g):.4f} V_cos={np.mean(vc_g):.4f}",
            flush=True,
        )

    bpt = sum(KV_HEADS * (rk // 2 + rv // 2 + 4) for rk, rv in zip(ranks_k, ranks_v))
    meta = {
        "bytes_per_token": bpt,
        "ridge": args.ridge,
        "calib_tokens": N_tot,
        "val_k_cos": round(float(np.mean(k_cos_all)), 5),
        "val_v_cos": round(float(np.mean(v_cos_all)), 5),
    }
    write_chrkvc(args.out, 2, args.sinks, args.recent, group_specs, items, meta)
    sz = os.path.getsize(args.out)
    print(
        f"Wrote {args.out} (v2, {sz/1e6:.2f} MB, {bpt/1024:.2f} KB/tok, "
        f"val K_cos={meta['val_k_cos']:.4f}, V_cos={meta['val_v_cos']:.4f}) in {time.time()-t0:.1f}s!",
        flush=True,
    )


def calibrate_v1(args, Ks: list[np.ndarray], Vs: list[np.ndarray], t0: float):
    if torch is None:
        raise SystemExit("--version 1 calibration requires PyTorch; use --version 2 for pure-NumPy calibration")
    ranks = [int(x) for x in args.ranks.split(",")]
    if len(ranks) != 4 or any(r <= 0 or r % 64 != 0 for r in ranks):
        raise SystemExit("--ranks must be 4 positive multiples of 64 (e.g. 1024,2048,2048,1024)")

    N_tot = Ks[0].shape[0]
    N_val = min(2048, max(256, N_tot // 10))
    N_tr = N_tot - N_val
    dev = torch.device(args.device)
    print(f"Calibrating CHRKVC1 v1: train={N_tr:,}, val={N_val:,} on {dev}", flush=True)

    items = []
    group_specs = []
    k_cos_all, v_cos_all = [], []

    def add_arr(name: str, arr: np.ndarray):
        arr = np.ascontiguousarray(arr)
        dt = "<f2" if arr.dtype == np.float16 else "<f4"
        items.append((name, dt, list(arr.shape), arr.astype(dt).tobytes()))

    for g, ((gname, gruns), rank) in enumerate(zip(GROUPS, ranks)):
        fidxs = [FULL_RUNS.index(r) for r in gruns]
        m = len(fidxs)
        D = m * 2 * KV_DIM
        X_np = np.concatenate(
            [np.concatenate([Ks[fi], Vs[fi]], axis=-1) for fi in fidxs],
            axis=-1,
        ).astype(np.float32)
        Xtr = torch.from_numpy(X_np[:N_tr]).to(dev)
        Xva = torch.from_numpy(X_np[N_tr:]).to(dev)

        mu = Xtr.mean(dim=0)
        Xc = Xtr - mu
        sd = Xc.std(dim=0).clamp(min=1e-5)
        wt = torch.ones(m, 2 * KV_DIM, device=dev)
        wt[:, :KV_DIM] = args.wk
        wt = wt.reshape(D)

        scale_in = wt / sd
        Xw_tr = Xc * scale_in
        C = (Xw_tr.T @ Xw_tr) / float(N_tr)
        _, evecs = torch.linalg.eigh(C)
        V_r = evecs[:, -rank:].flip(1)

        gen = torch.Generator(device=dev).manual_seed(args.seed + g)
        Q, _ = torch.linalg.qr(torch.randn(rank, rank, generator=gen, device=dev))
        U = V_r @ Q

        Z_tr = Xw_tr @ U
        step = (args.clip_sigma * Z_tr.std(dim=0).clamp(min=1e-6)) / 7.5
        E = (U * scale_in[:, None] / step[None, :]).T.contiguous()
        E_f16 = E.to(torch.float16)
        E_sim = E_f16.float()
        enc_bias_sim = -(E_sim @ mu) + 7.5

        Zq_tr = torch.round(Xtr @ E_sim.T + enc_bias_sim).clamp(0.0, 15.0) - 7.5
        Zq_va = torch.round(Xva @ E_sim.T + enc_bias_sim).clamp(0.0, 15.0) - 7.5

        Gmat = Zq_tr.T @ Zq_tr
        Gmat.diagonal().add_(args.ridge * float(N_tr))
        W_dec = torch.linalg.solve(Gmat, Zq_tr.T @ Xc)
        W_dec_f16 = W_dec.T.contiguous().to(torch.float16)
        W_dec_sim = W_dec_f16.float()

        Xh_va = (Zq_va @ W_dec_sim.T + mu).view(N_val, m, 2 * KV_DIM)
        Xv_va = Xva.view(N_val, m, 2 * KV_DIM)
        kc_g, vc_g = [], []
        for j, run in enumerate(gruns):
            kc = torch.nn.functional.cosine_similarity(
                Xv_va[:, j, :KV_DIM].reshape(-1, 128), Xh_va[:, j, :KV_DIM].reshape(-1, 128), dim=-1
            ).mean().item()
            vc = torch.nn.functional.cosine_similarity(
                Xv_va[:, j, KV_DIM:].reshape(-1, 128), Xh_va[:, j, KV_DIM:].reshape(-1, 128), dim=-1
            ).mean().item()
            kc_g.append(kc)
            vc_g.append(vc)
            k_cos_all.append(kc)
            v_cos_all.append(vc)

            s_k = j * 2 * KV_DIM
            s_v = s_k + KV_DIM
            add_arr(f"r{run:02d}.wk", W_dec_f16[s_k : s_k + KV_DIM].cpu().numpy())
            add_arr(f"r{run:02d}.wv", W_dec_f16[s_v : s_v + KV_DIM].cpu().numpy())
            add_arr(f"r{run:02d}.mu_k", mu[s_k : s_k + KV_DIM].cpu().numpy().astype(np.float32))
            add_arr(f"r{run:02d}.mu_v", mu[s_v : s_v + KV_DIM].cpu().numpy().astype(np.float32))

        add_arr(f"g{g}.enc", E_f16.cpu().numpy())
        add_arr(f"g{g}.enc_bias", enc_bias_sim.cpu().numpy().astype(np.float32))
        group_specs.append({"name": gname, "runs": gruns, "rank": rank})
        print(
            f"  Group {g} ({gname}, runs={gruns}, rank={rank:4d}, {rank//2:4d} B/tok): "
            f"val K_cos={np.mean(kc_g):.4f} V_cos={np.mean(vc_g):.4f}",
            flush=True,
        )
        del Xtr, Xva, Xc, Xw_tr, C, evecs, V_r, Q, U, Z_tr, E, E_f16, E_sim, Zq_tr, Zq_va, Gmat, W_dec, W_dec_f16, W_dec_sim
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    bpt = sum(r // 2 for r in ranks)
    meta = {
        "bytes_per_token": bpt,
        "wk": args.wk,
        "clip_sigma": args.clip_sigma,
        "ridge": args.ridge,
        "calib_tokens": N_tot,
        "val_k_cos": round(float(np.mean(k_cos_all)), 5),
        "val_v_cos": round(float(np.mean(v_cos_all)), 5),
    }
    write_chrkvc(args.out, 1, args.sinks, args.recent, group_specs, items, meta)
    sz = os.path.getsize(args.out)
    print(
        f"Wrote {args.out} (v1, {sz/1e6:.2f} MB, {bpt/1024:.2f} KB/tok, "
        f"val K_cos={meta['val_k_cos']:.4f}, V_cos={meta['val_v_cos']:.4f}) in {time.time()-t0:.1f}s!",
        flush=True,
    )


def build_hadamard_v2(args, t0: float):
    """Build a universal data-free 8-group per-run orthogonal Hadamard-128 dynamic-int4 v2 codec.

    Zero PCA truncation and zero calibration distribution shift: works identically across all
    inkling2_loop weights (Neutrino-2, Cherrin, Majorana-1) at 8.25 KB/tok (2.0x vs K8/V8, 3.9x vs FP16).
    """
    rng = np.random.default_rng(args.seed)
    items = []
    group_specs = []

    def add_arr(name: str, arr: np.ndarray):
        dt = "<f2" if arr.dtype == np.float16 else "<f4"
        items.append((name, dt, list(arr.shape), np.ascontiguousarray(arr).tobytes()))

    H128 = fwht_matrix(HEAD_DIM)
    for g, run in enumerate(FULL_RUNS):
        gname = f"R{run:02d}"
        enc_k = np.zeros((KV_HEADS, HEAD_DIM, HEAD_DIM), dtype=np.float16)
        enc_v = np.zeros((KV_HEADS, HEAD_DIM, HEAD_DIM), dtype=np.float16)
        wk = np.zeros((KV_HEADS, HEAD_DIM, HEAD_DIM), dtype=np.float16)
        wv = np.zeros((KV_HEADS, HEAD_DIM, HEAD_DIM), dtype=np.float16)
        for h in range(KV_HEADS):
            sk = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=HEAD_DIM)
            sv = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=HEAD_DIM)
            hk = H128 * sk[None, :]
            hv = H128 * sv[None, :]
            enc_k[h] = hk.astype(np.float16)
            wk[h] = hk.T.astype(np.float16)
            enc_v[h] = hv.astype(np.float16)
            wv[h] = hv.T.astype(np.float16)
        add_arr(f"g{g}.enc_k", enc_k)
        add_arr(f"g{g}.enc_k_bias", np.zeros((KV_HEADS, HEAD_DIM), dtype=np.float32))
        add_arr(f"g{g}.enc_v", enc_v)
        add_arr(f"g{g}.enc_v_bias", np.zeros((KV_HEADS, HEAD_DIM), dtype=np.float32))
        add_arr(f"r{run:02d}.wk", wk)
        add_arr(f"r{run:02d}.wv", wv)
        add_arr(f"r{run:02d}.mu_k", np.zeros((KV_DIM,), dtype=np.float32))
        add_arr(f"r{run:02d}.mu_v", np.zeros((KV_DIM,), dtype=np.float32))
        group_specs.append({"name": gname, "runs": [run], "rank": 0, "rank_k": HEAD_DIM, "rank_v": HEAD_DIM})

    bpt = len(FULL_RUNS) * KV_HEADS * (HEAD_DIM // 2 + HEAD_DIM // 2 + 4)
    meta = {
        "mode": "hadamard-8-universal",
        "bytes_per_token": bpt,
        "seed": args.seed,
    }
    write_chrkvc(args.out, 2, args.sinks, args.recent, group_specs, items, meta)
    sz = os.path.getsize(args.out)
    print(
        f"Wrote {args.out} (v2 universal Hadamard-128, {sz/1e6:.2f} MB, {bpt/1024:.2f} KB/tok) "
        f"in {time.time()-t0:.2f}s!",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Calibrate a clean-room CHRKVC1 (v1 or v2) cross-layer int4 KV codec.")
    ap.add_argument("--sessions", nargs="+", default=None, help="One or more CHERSES1 (--kv-bits 16) session files")
    ap.add_argument("--hadamard", action="store_true", help="Build universal data-free 8-group Hadamard-128 v2 codec (8.25 KB/tok, no sessions needed)")
    ap.add_argument("--out", required=True, help="Output .codec file path")
    ap.add_argument("--version", type=int, choices=[1, 2], default=2, help="2 = fast per-KV-head (default), 1 = monolithic")
    ap.add_argument("--ranks-k", default="128,160,160,128", help="v2 per-KV-head key ranks for L05,L11,L17,L23")
    ap.add_argument("--ranks-v", default="128,192,192,128", help="v2 per-KV-head value ranks for L05,L11,L17,L23")
    ap.add_argument("--ranks", default="1024,2048,2048,1024", help="v1 total group ranks for L05,L11,L17,L23")
    ap.add_argument("--sinks", type=int, default=16, help="Exact sink tokens at position 0..sinks")
    ap.add_argument("--recent", type=int, default=128, help="Exact recent window (128..=512 for bit-exact batching)")
    ap.add_argument("--max-train-tokens", type=int, default=24000, help="v2 max training tokens (0 = all)")
    ap.add_argument("--wk", type=float, default=1.4, help="v1 key emphasis weight relative to V during PCA")
    ap.add_argument("--clip-sigma", type=float, default=2.8, help="v1 symmetric int4 clip threshold in latent std devs")
    ap.add_argument("--ridge", type=float, default=1e-4, help="Ridge regularization factor for quantized decoder solve")
    ap.add_argument("--seed", type=int, default=42, help="Seed for deterministic latent orthogonal rotation")
    ap.add_argument("--device", default="cuda" if (torch is not None and torch.cuda.is_available()) else "cpu")
    args = ap.parse_args()

    if args.recent < 128 or args.recent > 512:
        raise SystemExit("--recent must be in 128..=512 to fit HOT_RING=640 with bit-identical batching")

    t0 = time.time()
    if args.hadamard:
        build_hadamard_v2(args, t0)
        return
    if not args.sessions:
        raise SystemExit("--sessions is required unless --hadamard is set")
    all_k = [[] for _ in range(8)]
    all_v = [[] for _ in range(8)]
    for sp in args.sessions:
        ks, vs = load_cherses1_full_kv(sp, args.sinks)
        print(f"Loaded {sp}: {ks[0].shape[0]:,} non-sink tokens", flush=True)
        for i in range(8):
            all_k[i].append(ks[i])
            all_v[i].append(vs[i])
    Ks = [np.concatenate(xs, axis=0) for xs in all_k]
    Vs = [np.concatenate(xs, axis=0) for xs in all_v]

    if args.version == 2:
        calibrate_v2(args, Ks, Vs, t0)
    else:
        calibrate_v1(args, Ks, Vs, t0)


if __name__ == "__main__":
    main()
