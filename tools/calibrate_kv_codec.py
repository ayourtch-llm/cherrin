#!/usr/bin/env python3
"""Clean-room Apache-2.0 CHRKVC1 cross-layer int4 KV codec calibrator.

Calibrates a 4-group physical-layer-shared int4 KV codec (L05, L11x3, L17x3, L23)
directly from one or more FP16 `CHERSES1` sessions produced by `cherrin read --kv-bits 16`.

Algorithm (pure linear algebra, zero backpropagation):
  1. Concatenate [K; V] across the runs in each physical full-attention group
     (L05=[5], L11=[11,23,35], L17=[17,29,41], L23=[47]), skipping the exact sinks [0..sinks).
  2. Standardize per channel and apply key emphasis weight `w_k` (default 1.4).
  3. Compute exact covariance eigenvectors (top `rank` components) and apply a
     deterministic orthogonal rotation Q so latent variance is balanced across coordinates.
  4. Quantize to 16 symmetric half-integer levels {-7.5, -6.5, ..., +7.5} using static
     per-channel scale `step = clip_sigma * std / 7.5`.
  5. Solve exact ridge regression decoder `W_dec` from quantized latent codes to centered
     [K; V] (compensating for int4 clipping/shrinkage).
  6. Pre-fold `sd`, `wt`, `step`, and `mu` into FP16 `enc`, `wk`, `wv` and FP32 `enc_bias`,
     `mu_k`, `mu_v`, and emit an atomic `CHRKVC1` file loadable by `cherrin --kv-codec`.
"""
import argparse
import json
import os
import struct
import time
import numpy as np
import torch

MAGIC = b"CHRKVC1\0"
GROUPS = [
    ("L05", [5]),
    ("L11", [11, 23, 35]),
    ("L17", [17, 29, 41]),
    ("L23", [47]),
]
FULL_RUNS = [5, 11, 17, 23, 29, 35, 41, 47]
KV_DIM = 1024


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


def quant_int4_from_biased(z_biased: torch.Tensor) -> torch.Tensor:
    # Input z_biased ALREADY includes +7.5 (exact match to runtime `E @ x + enc_bias`)!
    # Returns centered quantized value `q - 7.5` in {-7.5, -6.5, ..., +7.5}.
    return torch.round(z_biased).clamp(0.0, 15.0) - 7.5


def write_chrkvc1(out_path: str, sinks: int, recent: int, group_specs: list[dict], items: list[tuple], meta: dict):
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
                "version": 1,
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


def main():
    ap = argparse.ArgumentParser(description="Calibrate a clean-room CHRKVC1 cross-layer int4 KV codec.")
    ap.add_argument("--sessions", nargs="+", required=True, help="One or more CHERSES1 (--kv-bits 16) session files")
    ap.add_argument("--out", required=True, help="Output .codec file path")
    ap.add_argument("--ranks", default="1024,2048,2048,1024", help="Comma-separated ranks for L05,L11,L17,L23 (multiples of 64)")
    ap.add_argument("--sinks", type=int, default=16, help="Exact sink tokens at position 0..sinks")
    ap.add_argument("--recent", type=int, default=128, help="Exact recent window (>= 128 for bit-exact batching)")
    ap.add_argument("--wk", type=float, default=1.4, help="Key emphasis weight relative to V during PCA")
    ap.add_argument("--clip-sigma", type=float, default=2.8, help="Symmetric int4 clip threshold in latent std devs")
    ap.add_argument("--ridge", type=float, default=1e-4, help="Ridge regularization factor for quantized decoder solve")
    ap.add_argument("--seed", type=int, default=42, help="Seed for deterministic latent orthogonal rotation")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ranks = [int(x) for x in args.ranks.split(",")]
    if len(ranks) != 4 or any(r <= 0 or r % 64 != 0 for r in ranks):
        raise SystemExit("--ranks must be 4 positive multiples of 64 (e.g. 1024,2048,2048,1024)")
    if args.recent < 128:
        raise SystemExit("--recent must be >= 128 to preserve bit-identical batching")

    t0 = time.time()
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
    N_tot = Ks[0].shape[0]
    N_val = min(2048, max(256, N_tot // 10))
    N_tr = N_tot - N_val
    dev = torch.device(args.device)
    print(f"Total calibration tokens={N_tot:,} (train={N_tr:,}, held-out val={N_val:,}) on {dev}", flush=True)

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

        mu = Xtr.mean(dim=0)  # [D]
        Xc = Xtr - mu
        sd = Xc.std(dim=0).clamp(min=1e-5)  # [D]
        wt = torch.ones(m, 2 * KV_DIM, device=dev)
        wt[:, :KV_DIM] = args.wk
        wt = wt.reshape(D)

        scale_in = wt / sd  # [D]
        Xw_tr = Xc * scale_in
        C = (Xw_tr.T @ Xw_tr) / float(N_tr)
        _, evecs = torch.linalg.eigh(C)
        V_r = evecs[:, -rank:].flip(1)  # [D, rank]

        gen = torch.Generator(device=dev).manual_seed(args.seed + g)
        Q, _ = torch.linalg.qr(torch.randn(rank, rank, generator=gen, device=dev))
        U = V_r @ Q  # [D, rank]

        Z_tr = Xw_tr @ U  # [N_tr, rank]
        step = (args.clip_sigma * Z_tr.std(dim=0).clamp(min=1e-6)) / 7.5  # [rank]

        # Pre-folded encoder: z_norm = (x - mu) @ (diag(scale_in) @ U @ diag(1/step))
        # So row-major E [rank, D] gives q = clamp(round(E @ x + enc_bias), 0, 15)
        E = (U * scale_in[:, None] / step[None, :]).T.contiguous()  # [rank, D]
        enc_bias = -(E @ mu) + 7.5  # [rank]

        # Quantize using FP16 E (exact match to runtime GPU/CPU encoder!)
        E_f16 = E.to(torch.float16)
        E_sim = E_f16.float()
        enc_bias_sim = -(E_sim @ mu) + 7.5

        Zq_tr = quant_int4_from_biased(Xtr @ E_sim.T + enc_bias_sim)  # [N_tr, rank] in {-7.5..+7.5}
        Zq_va = quant_int4_from_biased(Xva @ E_sim.T + enc_bias_sim)

        # Solve optimal ridge decoder W_dec [rank, D] directly from quantized c ∈ {-7.5..+7.5} to (X - mu)!
        # This absorbs both `step` AND int4 shrinkage in one shot!
        Gmat = Zq_tr.T @ Zq_tr
        Gmat.diagonal().add_(args.ridge * float(N_tr))
        W_dec = torch.linalg.solve(Gmat, Zq_tr.T @ Xc)  # [rank, D]
        # Transpose to [D, rank] in FP16 for fast coalesced per-run wk/wv!
        W_dec_f16 = W_dec.T.contiguous().to(torch.float16)  # [D, rank]
        W_dec_sim = W_dec_f16.float()

        # Verify held-out FP16-simulated reconstruction fidelity!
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
    write_chrkvc1(args.out, args.sinks, args.recent, group_specs, items, meta)
    sz = os.path.getsize(args.out)
    print(
        f"Wrote {args.out} ({sz/1e6:.2f} MB, {bpt/1024:.2f} KB/tok, "
        f"val K_cos={meta['val_k_cos']:.4f}, V_cos={meta['val_v_cos']:.4f}) in {time.time()-t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
