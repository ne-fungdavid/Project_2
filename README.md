# Project 2 — Text-to-Image Generation

**IE 7615** | Northeastern University
**David Fung**

A text-to-image generative model combining a CLIP text encoder with a conditional diffusion model.

## Milestones

| # | Focus | Due | Status |
|---|---|---|---|
| 1 | Dataset, CLIP embeddings, baseline SD generation | End of Module 7 | Complete |
| 2 | Model integration, guidance/noise experiments | End of Module 10 | Complete |
| 3 | FID/IS evaluation, parameter sweeps | End of Module 12 | Done |
| 4 | Final report, gallery, presentation | End of Module 13 | Done |

## Milestone 1 (Complete)

`Milestone_1/DavidFung_Project2.Milestone1.ipynb` is a single, self-contained notebook with three tasks:

1. **Task 1 — Dataset curation**: loads Flickr30k (`umaru97/flickr30k_train_val_test`) from Hugging Face, cleans captions, filters by length (8–200 words), deduplicates, caps at 5,000 pairs, resizes to 512×512, and writes `data/curated/` + `manifest.csv`.
2. **Task 2 — CLIP embedding pipeline**: loads CLIP ViT-B/32, tokenizes a 75-pair sample, computes text & image embeddings (512-dim), reports cosine alignment, and projects the joint space with PCA.
3. **Task 3 — Baseline generation**: generates 16 prompt→image samples from Stable Diffusion v1-5 (512×512, guidance 10.0, 50 steps, seed 42 + index), compares each to its ground-truth Flickr image, and saves a side-by-side gallery.

Supporting documents: `Milestone_1/dataset_memo.md` (dataset memo) and `Milestone_1/proposal.md` (project proposal).

## Milestone 2 (Complete)

Trains a from-scratch text-conditional DDPM (U-Net + cosine schedule + classifier-free guidance, 64×64, CLIP ViT-L/14 text features) on the curated dataset, then runs the full prompt → embedding → conditioning → image pathway.

- `Milestone_2/Integration_Training.ipynb` — end-to-end training (best val 0.0417 over 1000 epochs; loss curve + training-progress GIF in `outputs/` / `gallery/`).
- `Milestone_2/Conditional_Generation.ipynb` — 16-prompt baseline gallery with ground-truth comparisons, plus guidance / steps / schedule / sampler sweeps.

## Milestone 3 (Done)

`Milestone_3/Evaluation.ipynb` evaluates the Milestone 2 model: FID + Inception Score on a held-out reference set (500 generated vs 500 held-out), CLIP prompt-to-image alignment (quantitative + qualitative), a parameter-sensitivity study consolidating the Milestone 2 sweeps, and a comparative evaluation against SD v1.5 on the same prompts and metrics, including a 2×2 (plus a fifth arm) resolution comparison matrix. Headline results: FID 230.41, IS 12.51 ± 26.72, mean CLIP alignment 0.1602 (20 held-out prompts); vs SD v1.5 — mean CLIP 0.1830 vs 0.2917 and FID 230.41 vs 113.20 on the shared sets, with SD *natively* at 64×64 (FID 303.05 / CLIP 0.1482) falling below our model on both metrics. Outputs in `Milestone_3/outputs/`.

## Milestone 4 (Done)

Finalisation & live demo:

- **`Milestone_4/Demo.ipynb`** — a working prompt-to-image demo (any prompt, a few seconds per image), in three tasks:
  1. *Ours vs SD v1.5 side-by-side rows* — 14 rows by default: 10 shared baseline prompts rendered instantly from the committed M3 outputs (same prompts, seeds `42+i`, settings) + 4 held-out prompts (evenly spaced from the 10% validation split) generated live (~0.5 s each); a `PASTE_PROMPTS` cell accepts 1–20 additional novel prompts (no ground-truth panel — both ours and SD v1.5 are generated live). Every row is logged to `Milestone_4/gallery/demo_manifest.csv` (prompt, seed, parameters, timings).
  2. *Ours standalone* — one free-form prompt → one 64×64 image (~0.5 s).
  3. *Guidance-scale sensitivity* — the same prompt at guidance 1 / 7.5 / 15.
- **`Milestone_4/Comparison20.ipynb`** — builds the 20-row comparison figure `gallery/comparison20_grid.png`: the prompt across each row above four labeled panels (Ground Truth 512 | Ours 64×64 | SD v1.5 512×512 | SD v1.5 native 64×64). Rows 1-16 are the shared Milestone 1-3 baseline set (ours/SD-512 reused from the M3 run; the native-64 SD renders re-made with M3 arm-3 settings, seeds `42+i`) and rows 17-20 are the extra images 1000 / 2000 / 3000 / 4000. Reuses `build_gallery.py` for every model and setting; generated panels are cached in `gallery/comparison20_cache/` (committed), so re-runs are instant.
- **`Milestone_4/build_gallery.py`** — the small script that records prompt / seed / parameters per example and builds the 24-example labeled gallery in `Milestone_4/gallery/final/`: 16 shared examples (Ground Truth | Ours 64×64 | SD v1.5 512×512) + 8 held-out examples (Ground Truth | Ours, drawn from the 10% validation split and not part of the shared 16-prompt set), each panel labeled with prompt, model, resolution, and seed; `gallery_metadata.json` adds a per-example "what it illustrates" note.

```bash
# build the gallery (from the repo root or Milestone_4/)
/home/davidfung/jupyterlab/.venv/bin/python build_gallery.py
# CPU fallback when the GPU is busy (e.g. another service holds GB10 memory)
M4_DEVICE=cpu /home/davidfung/jupyterlab/.venv/bin/python build_gallery.py
```

Local-only (gitignored) M4 docs: `final_report.md` (complete project report
incl. ethical reflection) and `slides_outline.md` (Module 14 presentation
outline).

## Structure

```
Project_2/
├── README.md
├── .gitignore
├── data/
│   └── curated/                    # 5000 image + caption pairs (M1; gitignored)
├── Milestone_1/                    # M1 notebook + proposal + dataset memo + baseline SD gallery
├── Milestone_2/
│   ├── Integration_Training.ipynb  # 1000-epoch training (checkpoints + loss curve in outputs/)
│   ├── Conditional_Generation.ipynb # 16-prompt gallery + guidance/steps/schedule/sampler sweeps
│   └── gallery/                    # baseline + sweep comparison grids
├── Milestone_3/
│   ├── Evaluation.ipynb            # FID/IS, alignment, sensitivity, 2×2+1 SD comparison matrix
│   └── outputs/                    # 500+500 image sets, SD baselines, metrics, grids (gitignored)
└── Milestone_4/
    ├── Demo.ipynb                  # live demo: side-by-side rows, live prompt, guidance sweep
    ├── Comparison20.ipynb          # 20-prompt × 4-arm comparison figure builder
    ├── build_gallery.py            # 24-example labeled gallery builder (M4_DEVICE=cpu fallback)
    ├── gallery/
    │   ├── final/                    # 24 labeled example panels (committed)
    │   │   └── gallery_metadata.json # per-example prompt, seed, params, note
    │   ├── demo_rows/                # demo row images + demo_manifest.csv
    │   ├── live/                     # Task 2 standalone live prompt image
    │   ├── comparison20_grid.png     # single tall figure: 20 rows × 4 panels
    │   ├── comparison20_cache/       # generated panels (ours/SD for extra images, native-64 set)
    │   └── guidance_demo/            # Task 3 guidance 1/7.5/15 images
    └── (final_report.md and slides_outline.md are local-only, gitignored)
```

## Environment

- Python 3.10+ (verified on 3.12)
- PyTorch (CPU or CUDA — Milestone 1 completed on CPU)
- `transformers` (CLIP), `diffusers` (Stable Diffusion)
- `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `pillow`, `tqdm`
- M2 training + generation ran on an **NVIDIA GB10** GPU (bf16, batch 256); M3–M4 use the same GPU
- `clean-fid` (FID) is required for Milestone 3 (venv pinned to `scipy==1.14.1`); Inception Score is computed directly with torchvision InceptionV3 (`torchmetrics` not needed)

## Reproduce (Milestone 1)

```bash
pip install torch transformers diffusers pillow numpy pandas matplotlib scikit-learn tqdm
jupyter notebook Milestone_1/DavidFung_Project2.Milestone1.ipynb
```

- The dataset and both models download automatically from Hugging Face on first run.
- Runs on CPU or GPU. On CPU the 16-image baseline generation takes ~22 minutes; on a GPU it is much faster.
- Outputs are written to `data/curated/` and `Milestone_1/gallery/`.

## Reproduce (Milestones 2–4)

Requires the GB10 GPU environment (checkpoint, embeddings and gallery are already in `Milestone_2/outputs/` and `Milestone_2/gallery/`).

```bash
jupyter notebook Milestone_2/Integration_Training.ipynb   # or Conditional_Generation.ipynb
jupyter notebook Milestone_3/Evaluation.ipynb
jupyter notebook Milestone_4/Demo.ipynb

# M4 labeled gallery (24 examples), standalone — no notebook required
/home/davidfung/jupyterlab/.venv/bin/python Milestone_4/build_gallery.py
M4_DEVICE=cpu /home/davidfung/jupyterlab/.venv/bin/python Milestone_4/build_gallery.py  # CPU fallback

# FID (M3 protocol; venv pinned to scipy==1.14.1)
clean-fid Milestone_3/outputs/generated/ Milestone_3/outputs/reference/
```
