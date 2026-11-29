"""C.2/C.3 Show forward noising, then train the class-conditional DDPM."""
import argparse, json, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS, CKPT, DEVICE, UHAT_ROOT, count_params
import torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from uhat import load_uhat_characters
from viz import save_grid
from part_c_diffusion.ddpm import make_unet, Schedule, l_simple

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=40)
args = ap.parse_args()
torch.manual_seed(0)

x_tr, y_tr, names = load_uhat_characters(UHAT_ROOT, "train")
x_tr = x_tr * 2 - 1                                   # [0,1] -> [-1,1]
sched = Schedule(device=DEVICE)
print(f"abar_T = {sched.alpha_bars[-1].item():.2e}  (should be about 4e-5)")

# C.2 forward process on one training image
ts = [0, 100, 250, 500, 750, 999]
x0 = x_tr[:1].to(DEVICE).repeat(len(ts), 1, 1, 1)
xt = sched.q_sample(x0, torch.tensor(ts, device=DEVICE), torch.randn_like(x0))
save_grid((xt + 1) / 2, RESULTS / "ddpm_forward.png", nrow=len(ts), titles=[f"t={t}" for t in ts])

unet = make_unet().to(DEVICE)
opt = torch.optim.Adam(unet.parameters(), lr=2e-4)
print("U-Net parameters:", count_params(unet))
losses, t0 = [], time.time()
for ep in range(1, args.epochs + 1):
    unet.train()
    perm = torch.randperm(len(x_tr)); tot, n = 0.0, 0
    for i in range(0, len(perm), 128):
        idx = perm[i:i + 128]
        xb, yb = x_tr[idx].to(DEVICE), y_tr[idx].to(DEVICE)
        loss = l_simple(unet, sched, xb, yb)
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item() * len(idx); n += len(idx)
    losses.append(tot / n)
    print(f"epoch {ep:2d}  L_simple {losses[-1]:.4f}")
    torch.save(unet.state_dict(), CKPT / "ddpm_unet.pt")   # checkpoint every epoch (Colab can disconnect)

json.dump({"losses": losses, "params": count_params(unet), "seconds": time.time() - t0, "classes": names},
          open(RESULTS / "ddpm_train_log.json", "w"), indent=1)
plt.plot(range(1, len(losses) + 1), losses); plt.xlabel("epoch"); plt.ylabel("L_simple")
plt.title("DDPM training"); plt.savefig(RESULTS / "ddpm_loss.png", dpi=120, bbox_inches="tight")
