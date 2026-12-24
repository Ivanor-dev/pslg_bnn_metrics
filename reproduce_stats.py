import json
from pathlib import Path
import numpy as np
from scipy import stats


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    keys = list(pvals.keys())
    m = len(keys)
    order = sorted(range(m), key=lambda i: pvals[keys[i]])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[keys[idx]])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return {keys[i]: adj[i] for i in range(m)}


def fmt(arr):
    a = np.asarray(arr, dtype=float)
    return f"{a.mean():.2f} +/- {a.std(ddof=1):.2f}"


def fmt_lpips(arr):
    a = np.asarray(arr, dtype=float)
    return f"{a.mean():.3f} +/- {a.std(ddof=1):.3f}"


def main():
    root = Path(__file__).parent / "results"

    # === 1. CIFAR-10 ===
    cifar = json.loads((root / "cifar10_metrics_cache_p9995.json").read_text(encoding="utf-8"))
    models_c = [
        "dcgan_fp32", "dcgan_int8_p9995", "bdcgan_1bit",
        "pslg_fp32", "pslg_bnn", "pslg_w8a8_p9995", "pslg_w8a16_p9995",
        "pslg_bin_fc1", "pslg_no_bireal",
    ]
    seeds_c = ["s0", "s1", "s2"]

    print("=== CIFAR-10 (3 seeds, N=10,000) ===")
    series_c = {}
    for m in models_c:
        kids = [cifar[f"{m}_{s}"]["kid_1e3"] for s in seeds_c]
        fids = [cifar[f"{m}_{s}"]["fid"] for s in seeds_c]
        lps = [cifar[f"{m}_{s}"]["lpips"] for s in seeds_c]
        series_c[m] = {"kid": np.array(kids), "fid": np.array(fids), "lpips": np.array(lps)}
        print(f"{m:20s} | KIDx1e3={fmt(kids):14s} | FID={fmt(fids):14s} | LPIPS={fmt_lpips(lps)}")

    print("\n--- Paired PTQ deltas (CIFAR-10) ---")
    for base, ptq in [
        ("dcgan_fp32", "dcgan_int8_p9995"),
        ("pslg_bnn", "pslg_w8a8_p9995"),
        ("pslg_bnn", "pslg_w8a16_p9995"),
    ]:
        dk = series_c[ptq]["kid"] - series_c[base]["kid"]
        df = series_c[ptq]["fid"] - series_c[base]["fid"]
        pk = float(stats.ttest_rel(series_c[ptq]["kid"], series_c[base]["kid"]).pvalue)
        pf = float(stats.ttest_rel(series_c[ptq]["fid"], series_c[base]["fid"]).pvalue)
        print(
            f"{ptq} - {base:10s} | dKID={dk.mean():+.2f} +/- {dk.std(ddof=1):.2f} (p={pk:.4f}) "
            f"| dFID={df.mean():+.2f} +/- {df.std(ddof=1):.2f} (p={pf:.4f})"
        )

    print("\n--- Holm-adjusted Welch FID tests vs. pslg_bnn (4 independent comparisons) ---")
    ref = series_c["pslg_bnn"]["fid"]
    raw_p = {
        comp: float(stats.ttest_ind(series_c[comp]["fid"], ref, equal_var=False).pvalue)
        for comp in ["bdcgan_1bit", "pslg_fp32", "pslg_bin_fc1", "pslg_no_bireal"]
    }
    holm_p = holm_bonferroni(raw_p)
    for comp in raw_p:
        print(f"{comp:16s} | Welch p={raw_p[comp]:.5f} | Holm p={holm_p[comp]:.5f}")

    # === 2. CelebA-64 ===
    celeba_dir = root / "celeba64"
    if not celeba_dir.exists():
        return

    grouped = {}
    for p in sorted(celeba_dir.rglob("metrics_*.json")):
        model_key = p.parent.name.rsplit("_seed", 1)[0]
        seed_key = p.parent.name.rsplit("_seed", 1)[-1]
        grouped.setdefault((model_key, p.stem), {})[seed_key] = json.loads(p.read_text(encoding="utf-8"))

    print("\n=== CelebA-64 (3 seeds, N=10,000) ===")
    for (m, kind), sd in sorted(grouped.items()):
        keys = sorted(sd.keys())
        kids = [sd[k]["kid_x1e3"] for k in keys]
        fids = [sd[k]["fid"] for k in keys]
        lps = [sd[k]["lpips"] for k in keys]
        print(f"{m}_{kind:16s} | KIDx1e3={fmt(kids):14s} | FID={fmt(fids):14s} | LPIPS={fmt_lpips(lps)}")

    print("\n--- Paired PTQ deltas (CelebA-64) ---")
    for m in ["dcgan_fp32_r64", "pslg_bnn_r64"]:
        ema = grouped.get((m, "metrics_ema"), {})
        ptq = grouped.get((m, "metrics_ptq_w8a8"), {})
        keys = sorted(set(ema) & set(ptq))
        dk = np.array([ptq[k]["kid_x1e3"] - ema[k]["kid_x1e3"] for k in keys])
        df = np.array([ptq[k]["fid"] - ema[k]["fid"] for k in keys])
        print(
            f"{m:16s} | dKID={dk.mean():+.2f} +/- {dk.std(ddof=1):.2f} {np.round(dk, 2).tolist()} "
            f"| dFID={df.mean():+.2f} +/- {df.std(ddof=1):.2f} {np.round(df, 2).tolist()}"
        )


if __name__ == "__main__":
    main()