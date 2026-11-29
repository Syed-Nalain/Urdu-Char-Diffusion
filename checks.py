"""Correctness checks: alpha_bar_T is about 4e-5 and x_T is almost pure noise."""
import torch
import common  # noqa: F401
from part_c_diffusion.ddpm import Schedule
s = Schedule(); ab = s.alpha_bars[-1].item()
x0 = torch.ones(1, 1, 28, 28); xt = s.q_sample(x0, torch.tensor([1000]), torch.zeros_like(x0))
print(f"alpha_bar_T = {ab:.3e} | signal left in x_T = {xt.mean().item():.4f}")
assert ab < 1e-4
print("OK")
