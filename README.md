# Writing Urdu characters with a diffusion model (DDPM from scratch)

A **class-conditional DDPM** that writes a requested Urdu character in new handwriting, starting from pure noise.
The noise schedule, forward process, `L_simple` training loop and ancestral sampler are written by hand;
only the U-Net *architecture* comes from `diffusers.UNet2DModel` (random init, **no** diffusers scheduler or pipeline).

| | |
|---|---|
| Data | UHaT, 40 Urdu character classes, 28×28, scaled to [-1, 1] |
| Schedule | T = 1000, β linear 1e-4 → 0.02, ᾱ_T ≈ 4.0e-5 |
| Model | U-Net (32/64/128 channels, attention at the lower resolutions), 40 class embeddings, 4.03 M params |
| Training | Adam 2e-4, batch 128, 40 epochs (about 37 min on a T4) |

## Results
Final `L_simple` = **0.023**.

| 8 samples per character (row label = requested character) |
|---|
| ![](results/ddpm_samples_40x8.png) |

| Forward noising | Denoising one sample |
|---|---|
| ![](results/ddpm_forward.png) | ![](results/ddpm_denoising.png) |

Samples are sharp and most letters are clearly right. The weakest are letters that differ only by their dots
(e.g. rhraa, zhaa, sheen, dhaal), where the dots are wrong or smudged.

**Blind test:** `results/blind_test_sheet.png` holds one shuffled sample per character; the answer key is in
`results/blind_test_key.csv`. Try guessing before you look!

## Run
```bash
pip install -r requirements.txt
# download UHaT data.zip (https://zenodo.org/records/3670611) and unzip into starter/data/uhat/
python checks.py
python part_c_diffusion/train.py     # --epochs N
python part_c_diffusion/sample.py
python app.py
```

## Files
- `part_c_diffusion/ddpm.py`: schedule, `q_sample`, `l_simple`, `sample` (DDPM Algorithms 1 & 2)
- `part_c_diffusion/train.py`, `sample.py`: training, 40×8 grid, denoising figure, blind-test sheet

## Weights
Trained weights are not committed. Download them from: _link coming soon_ and put them in `checkpoints/`.

## Acknowledgement
Built as a self-learning project (part of a four-part series, *Four Ways to Generate*: MAE, VAE, diffusion, RAG), with help from an AI coding assistant. Trained on a free Colab T4.
