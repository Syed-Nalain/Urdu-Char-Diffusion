"""C.5 40x8 sample grid, denoising trajectory, and the blind-test sheet (Section 3.3)."""
import csv, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS, CKPT, DEVICE
import torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from viz import save_grid
from part_c_diffusion.ddpm import make_unet, Schedule, sample

names = json.load(open(RESULTS / "ddpm_train_log.json"))["classes"]
unet = make_unet().to(DEVICE); unet.load_state_dict(torch.load(CKPT / "ddpm_unet.pt", map_location=DEVICE)); unet.eval()
sched = Schedule(device=DEVICE)
g = torch.Generator(device=DEVICE).manual_seed(0)

# 40 x 8 grid, one row per character
y = torch.arange(40, device=DEVICE).repeat_interleave(8)
imgs = torch.cat([sample(unet, sched, y[i:i + 80], generator=g)[0].cpu() for i in range(0, 320, 80)])
imgs = (imgs + 1) / 2
fig, axes = plt.subplots(40, 8, figsize=(6, 32))
for r in range(40):
    for c in range(8):
        ax = axes[r, c]; ax.imshow(imgs[r * 8 + c, 0], cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
    axes[r, 0].set_ylabel(names[r], rotation=0, ha="right", va="center", fontsize=8)
fig.tight_layout(); fig.savefig(RESULTS / "ddpm_samples_40x8.png", dpi=110); plt.close(fig)

# denoising of one sample
ts = (999, 750, 500, 250, 100, 0)
_, snaps = sample(unet, sched, torch.tensor([0], device=DEVICE), snapshots=ts, generator=g)
save_grid(torch.cat([(snaps[t] + 1) / 2 for t in ts]), RESULTS / "ddpm_denoising.png", nrow=6,
          titles=[f"t={t}" for t in ts])

# blind recognisability test: one sample per character, shuffled
x, _ = sample(unet, sched, torch.arange(40, device=DEVICE), generator=g)
order = list(range(40)); random.Random(123).shuffle(order)
blind = ((x.cpu() + 1) / 2)[order]
save_grid(blind, RESULTS / "blind_test_sheet.png", nrow=8, titles=[f"#{i + 1}" for i in range(40)])
with open(RESULTS / "blind_test_key.csv", "w", newline="", encoding="utf8") as f:   # don't look before guessing!
    w = csv.writer(f); w.writerow(["image", "true_character"])
    for i, c in enumerate(order):
        w.writerow([i + 1, names[c]])
print("saved grid, denoising, blind_test_sheet.png (+ hidden key)")
