"""Gradio demo: pick an Urdu character and generate 8 new handwritten samples with the DDPM."""
import json, torch, numpy as np, gradio as gr
from common import CKPT, DEVICE, RESULTS
from part_c_diffusion.ddpm import make_unet, Schedule, sample

unet = make_unet().to(DEVICE); unet.load_state_dict(torch.load(CKPT / "ddpm_unet.pt", map_location=DEVICE)); unet.eval()
sched = Schedule(device=DEVICE)
names = json.load(open(RESULTS / "ddpm_train_log.json"))["classes"]

def gen(c):
    x, _ = sample(unet, sched, torch.full((8,), names.index(c), device=DEVICE))
    return [(((t[0].cpu() + 1) / 2).numpy() * 255).astype(np.uint8).repeat(4, 0).repeat(4, 1) for t in x]

with gr.Blocks(title="Urdu DDPM") as demo:
    gr.Markdown("# Class-conditional DDPM: write a requested Urdu character")
    c = gr.Dropdown(names, value=names[0], label="character"); b = gr.Button("Generate 8 samples")
    g = gr.Gallery(columns=8); b.click(gen, c, g)
demo.launch()
