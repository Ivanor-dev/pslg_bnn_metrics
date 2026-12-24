import argparse
import random
import shutil
from pathlib import Path
import numpy as np
from PIL import Image


def make_grid(images, labels, out_path: Path, mode: str, seed: int):
    pad, res = 2, images.shape[1]
    canvas = np.full((4 * res + 5 * pad, 4 * res + 5 * pad, 3), 255, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    for cls in range(4):
        pool = np.where(labels == cls)[0]
        chosen = pool[:4] if mode == "first" else rng.choice(pool, size=4, replace=False)
        for col, idx in enumerate(chosen):
            y0, x0 = pad + cls * (res + pad), pad + col * (res + pad)
            canvas[y0:y0 + res, x0:x0 + res] = images[idx]
    Image.fromarray(canvas).save(out_path)
    print(f"Saved grid: {out_path} (mode={mode}, seed={seed})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=Path("samples/silicon_samples.npz"))
    ap.add_argument("--real-dir", type=Path, required=False, help="Local dir with 10,000 real 64x64 CelebA test PNGs")
    ap.add_argument("--grid-mode", choices=["random", "first"], default="random")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    data = np.load(args.npz)
    images, labels = data["images"], data["labels"]
    make_grid(images, labels, Path("samples/grid_uncurated_4x4.png"), args.grid_mode, args.seed)

    if args.real_dir is None:
        return

    import lpips
    import torch
    import torch_fidelity

    tmp_dir = Path("_tmp_silicon_pngs")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir()
    for i, im in enumerate(images):
        Image.fromarray(im).save(tmp_dir / f"sil_{i:04d}.png")

    metrics = torch_fidelity.calculate_metrics(
        input1=str(tmp_dir),
        input2=str(args.real_dir),
        cuda=torch.cuda.is_available(),
        isc=False, fid=True, kid=True,
        kid_subset_size=100, kid_subsets=100, verbose=False,
    )
    print(
        f"KIDx1e3 = {metrics['kernel_inception_distance_mean']*1e3:.2f} "
        f"+/- {metrics['kernel_inception_distance_std']*1e3:.2f} | "
        f"FID_1k = {metrics['frechet_inception_distance']:.2f}"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fn = lpips.LPIPS(net="alex").to(device).eval()
    tensors = torch.from_numpy(images.astype(np.float32) / 127.5 - 1.0).permute(0, 3, 1, 2)

    def pair_lpips(pool, n_pairs):
        r = random.Random(42)
        pairs = [r.sample(pool, 2) for _ in range(n_pairs)]
        vals = []
        with torch.no_grad():
            for s in range(0, len(pairs), 64):
                ch = pairs[s:s + 64]
                a = torch.stack([tensors[i] for i, _ in ch]).to(device)
                b = torch.stack([tensors[j] for _, j in ch]).to(device)
                vals.extend(fn(a, b).view(-1).cpu().tolist())
        return float(np.mean(vals)), float(np.std(vals))

    g_m, g_s = pair_lpips(list(range(len(images))), 1000)
    i_m = float(np.mean([pair_lpips(np.where(labels == c)[0].tolist(), 250)[0] for c in range(4)]))
    print(f"LPIPS global = {g_m:.3f} +/- {g_s:.3f} | intra-class = {i_m:.3f}")
    shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    main()