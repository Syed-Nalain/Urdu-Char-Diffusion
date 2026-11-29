"""DDPM written from scratch: schedule, forward noising, L_simple, ancestral sampling.
Only the U-Net architecture comes from diffusers (random init, no scheduler/pipeline)."""
import torch
import torch.nn.functional as F
from diffusers import UNet2DModel

T = 1000


def make_unet():
    return UNet2DModel(
        sample_size=28, in_channels=1, out_channels=1, layers_per_block=2,
        block_out_channels=(32, 64, 128),
        down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
        num_class_embeds=40)


class Schedule:
    """Linear beta schedule. Arrays are indexed by t-1 for t = 1..T."""
    def __init__(self, T=T, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = T
        self.betas = torch.linspace(beta_start, beta_end, T, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x0, t, eps):
        """x_t = sqrt(abar_t) x0 + sqrt(1-abar_t) eps, t is a LongTensor in 1..T (t=0 returns x0)."""
        ab = torch.where(t > 0, self.alpha_bars[(t - 1).clamp(min=0)], torch.ones_like(t, dtype=x0.dtype))
        ab = ab.view(-1, 1, 1, 1)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * eps


def l_simple(unet, sched, x0, y):
    """DDPM Algorithm 1 loss for one batch."""
    t = torch.randint(1, sched.T + 1, (x0.shape[0],), device=x0.device)
    eps = torch.randn_like(x0)
    xt = sched.q_sample(x0, t, eps)
    return F.mse_loss(unet(xt, t, class_labels=y).sample, eps)


@torch.no_grad()
def sample(unet, sched, y, snapshots=(), generator=None):
    """DDPM Algorithm 2. y: (N,) class labels. Returns final x0 in [-1,1] and
    {t: x_t} for every t in `snapshots` (x_t is the state after the step from t+1;
    t=999 is one step from pure noise, t=0 is the final image)."""
    dev = y.device
    x = torch.randn(len(y), 1, 28, 28, device=dev, generator=generator)
    snaps = {}
    for t in range(sched.T, 0, -1):
        tt = torch.full((len(y),), t, device=dev, dtype=torch.long)
        eps = unet(x, tt, class_labels=y).sample
        a, ab, b = sched.alphas[t - 1], sched.alpha_bars[t - 1], sched.betas[t - 1]
        mean = (x - (1 - a) / (1 - ab).sqrt() * eps) / a.sqrt()
        if t > 1:
            x = mean + b.sqrt() * torch.randn(x.shape, device=dev, generator=generator)
        else:
            x = mean                                      # z = 0 at the last step
        # x is now x_{t-1}
        if (t - 1) in snapshots:
            snaps[t - 1] = x.clamp(-1, 1).cpu()
    return x.clamp(-1, 1), snaps
