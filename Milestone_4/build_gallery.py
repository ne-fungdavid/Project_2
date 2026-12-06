"""Build the Milestone 4 labeled gallery (20+ examples, with SD v1.5 comparison).

Reuses committed-artifact generations where possible and only generates what is
missing. For each example it records prompt / seed / parameters / what-it-illustrates
(gallery_metadata.json) and saves a labeled side-by-side comparison:
ground truth | our 64x64 | SD v1.5 512x512.

Examples (24 total):
  * 16 shared baseline prompts (evenly spaced over the full manifest, the same
    set as Milestones 1/2) - reused from Milestone_2/gallery/baseline/base_XX.png
    when present
  * 8 held-out val prompts (evenly spaced over the 10% holdout) - generated
    here with the M2 checkpoint (same selection and seeds as the demo notebook)

SD v1.5 comparison (the 16 baseline prompts, M1 settings: 512x512, guidance
10.0, 50 steps, seed 42 + index):
  * reused from Milestone_3/outputs/sd_baseline/ when present, otherwise
    generated here with the SD v1.5 pipeline; use --skip-sd when diffusers /
    the SD weights are unavailable.

Run:
    python build_gallery.py            # full gallery
    python build_gallery.py --smoke    # 2 baseline + 2 held-out, quick sanity
    python build_gallery.py --skip-sd  # omit the SD comparison panels
"""
import os
import json
import math
import time
import random
import argparse

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

# Project root: first candidate containing the manifest (any CWD on the host,
# or /workspace inside the GPU container once the project is mapped there)
CANDIDATE_ROOTS = [os.getcwd(), os.path.dirname(os.getcwd()),
                  "/home/davidfung/jupyterlab/project_2", "/workspace"]
PROJECT_ROOT = next((r for r in CANDIDATE_ROOTS
                    if os.path.isfile(os.path.join(r, "data", "curated", "manifest.csv"))), None)
assert PROJECT_ROOT is not None, "manifest.csv not found in: " + ", ".join(CANDIDATE_ROOTS)

# Paths (all derived from PROJECT_ROOT)
DATA_DIR      = os.path.join(PROJECT_ROOT, "data")
CURATED_DIR   = os.path.join(DATA_DIR, "curated")
MANIFEST_PATH = os.path.join(CURATED_DIR, "manifest.csv")
M2_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "Milestone_2", "outputs")
M2_BASE_DIR   = os.path.join(PROJECT_ROOT, "Milestone_2", "gallery", "baseline")
M3_SD_DIR     = os.path.join(PROJECT_ROOT, "Milestone_3", "outputs", "sd_baseline")
GALLERY_DIR   = os.path.join(PROJECT_ROOT, "Milestone_4", "gallery", "final")
os.makedirs(GALLERY_DIR, exist_ok=True)

# Checkpoint: final (epoch-1000) first, fall back to best-val (same order as M2/M3)
CHECKPOINT_PATH = os.path.join(M2_OUTPUT_DIR, "ddpm_text_conditional_l14_1000ep.pt")
CKPT_LABEL = "final (epoch 1000)"
if not os.path.exists(CHECKPOINT_PATH):
    CHECKPOINT_PATH = os.path.join(M2_OUTPUT_DIR, "ddpm_best_val_l14_1000ep.pt")
    CKPT_LABEL = "best-val (fallback)"

# Models - must match the trained checkpoint (ViT-L/14, 768-d)
CLIP_MODEL_NAME = "openai/clip-vit-large-patch14"
SD_MODEL_NAME   = "runwayml/stable-diffusion-v1-5"

# Generation settings (Milestone 2 baseline)
GLOBAL_SEED   = 42
BASE_GUIDANCE = 10
BASE_STEPS    = 50

random.seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)
torch.manual_seed(GLOBAL_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(GLOBAL_SEED)
DEVICE = torch.device(os.environ.get(
    "M4_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))

print(f"Device:     {DEVICE}")
print(f"Checkpoint: {CHECKPOINT_PATH} ({CKPT_LABEL})")
print(f"Gallery ->  {GALLERY_DIR}")

# ============ model architecture (identical to Milestone 2) ============
def sinusoidal_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
    args = t[:, None].float() * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

class TimestepEmbed(nn.Module):
    def __init__(self, sin_dim=256, cond_dim=256):
        super().__init__()
        self.sin_dim = sin_dim
        self.mlp = nn.Sequential(nn.Linear(sin_dim, sin_dim * 4), nn.GELU(),
                                 nn.Linear(sin_dim * 4, cond_dim))
    def forward(self, t):
        return self.mlp(sinusoidal_embedding(t, self.sin_dim))

class AdaGNBlock(nn.Module):
    def __init__(self, in_c, out_c, cond_dim, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_c)
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.adapt1 = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * in_c))
        self.adapt2 = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * out_c))
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()
    def _modulate(self, x, norm, adapt, cond):
        gamma, beta = adapt(cond).chunk(2, dim=-1)
        return gamma[..., None, None] * norm(x) + beta[..., None, None]
    def forward(self, x, cond):
        h = F.silu(self._modulate(x, self.norm1, self.adapt1, cond))
        h = self.conv1(h)
        h = F.silu(self._modulate(h, self.norm2, self.adapt2, cond))
        h = self.conv2(h)
        return h + self.skip(x)

class DownBlock(nn.Module):
    def __init__(self, in_c, out_c, cond_dim):
        super().__init__()
        self.res1 = AdaGNBlock(in_c, out_c, cond_dim)
        self.res2 = AdaGNBlock(out_c, out_c, cond_dim)
        self.down = nn.Conv2d(out_c, out_c, 3, stride=2, padding=1)
    def forward(self, x, cond):
        h = self.res1(x, cond); h = self.res2(h, cond)
        return self.down(h)

class UpBlock(nn.Module):
    def __init__(self, in_c, skip_c, out_c, cond_dim):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2)
        self.res1 = AdaGNBlock(in_c + skip_c, out_c, cond_dim)
        self.res2 = AdaGNBlock(out_c, out_c, cond_dim)
    def forward(self, x, skip, cond):
        h = torch.cat([self.up(x), skip], dim=1)
        return self.res2(self.res1(h, cond), cond)

class TextConditionedUNet(nn.Module):
    def __init__(self, in_channels=3, base=64, cond_dim=256, text_dim=768):
        super().__init__()
        self.time_embed = TimestepEmbed(256, cond_dim)
        self.text_embed = nn.Sequential(nn.Linear(text_dim, cond_dim), nn.GELU())
        self.null_text  = nn.Parameter(torch.randn(text_dim) * 0.02)
        c = [base, base * 2, base * 4, base * 8]
        self.input_conv = nn.Conv2d(in_channels, base, 3, padding=1)
        self.downs = nn.ModuleList([DownBlock(c[i], c[i + 1], cond_dim) for i in range(3)])
        self.mid1 = AdaGNBlock(c[3], c[3], cond_dim)
        self.mid2 = AdaGNBlock(c[3], c[3], cond_dim)
        self.ups = nn.ModuleList([UpBlock(c[i + 1], c[i + 1], c[i], cond_dim)
                                  for i in range(2, -1, -1)])
        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, in_channels, 3, padding=1)
    def forward(self, x, t, text_emb):
        cond = self.time_embed(t) + self.text_embed(text_emb)
        h = self.input_conv(x)
        skips = [h]
        for d in self.downs:
            h_res = d.res1(h, cond)
            h_res = d.res2(h_res, cond)
            skips.append(h_res)
            h = d.down(h_res)
        h = F.silu(self.mid1(h, cond)); h = self.mid2(h, cond)
        for u in self.ups:
            h = u(h, skips.pop(), cond)
        return self.out_conv(F.silu(self.out_norm(h)))

# ============ diffusion process (identical to Milestone 2) ============
def cosine_beta_schedule(T, s=0.008):
    steps = T + 1
    t = torch.linspace(0, 1, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999).float()

def linear_beta_schedule(T):
    return torch.linspace(0.0001, 0.02, T).float()

class GaussianDiffusion:
    """Epsilon-prediction DDPM with cosine/linear schedules, DDIM + DDPM samplers, CFG."""
    def __init__(self, T, schedule="cosine", device="cpu"):
        self.T = T
        self.device = device
        self.schedule = schedule
        self.betas = (cosine_beta_schedule(T) if schedule == "cosine"
                      else linear_beta_schedule(T)).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0))
        self.sqrt_alphas_cumprod = self.alphas_cumprod.sqrt()
        self.sqrt_one_minus_alphas_cumprod = (1.0 - self.alphas_cumprod).sqrt()
        self.posterior_mean_coef1 = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = self.alphas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_var = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

    def _cfg_eps(self, model, x, t, text_emb, guidance_scale):
        t_batch = torch.tensor([t], device=x.device, dtype=torch.long)
        null = model.null_text
        if null.dim() == 1:
            null = null.unsqueeze(0)
        eps_cond   = model(x, t_batch, text_emb)
        eps_uncond = model(x, t_batch, null)
        return eps_uncond + guidance_scale * (eps_cond - eps_uncond)

    def ddim_prev(self, xt, t, eps, a_prev, eta=0.0):
        a_t = self.alphas_cumprod[t]
        x0_pred = (xt - self.sqrt_one_minus_alphas_cumprod[t] * eps) / self.sqrt_alphas_cumprod[t]
        x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
        sigma = eta * ((1.0 - a_prev) / (1.0 - a_t)).sqrt() * (1.0 - a_t / a_prev).sqrt()
        dir_xt = (1.0 - a_prev - sigma ** 2).clamp(min=0.0).sqrt() * eps
        x_prev = a_prev.sqrt() * x0_pred + dir_xt
        if eta > 0:
            x_prev = x_prev + sigma * torch.randn_like(xt)
        return x_prev

    def sample_ddim(self, model, text_emb, guidance_scale, n_steps, seed=42, eta=0.0,
                    device="cpu", img_size=32, channels=3):
        model.eval()
        gen = torch.Generator().manual_seed(seed)
        step = max(1, self.T // n_steps)
        timesteps = list(range(self.T - step, -1, -step))
        x = torch.randn(1, channels, img_size, img_size, generator=gen).to(device)
        with torch.no_grad():
            for i, t in enumerate(timesteps):
                eps = self._cfg_eps(model, x, t, text_emb, guidance_scale)
                t_prev = timesteps[i + 1] if (i + 1) < len(timesteps) else 0
                x = self.ddim_prev(x, t, eps, self.alphas_cumprod[t_prev], eta)
        return torch.clamp(x, -1.0, 1.0)

# ============ helpers ============
def clean_caption(text):
    return ' '.join(str(text).strip().lower().split())

def tensor_to_pil(x):
    x = (x + 1) / 2
    x = x.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    x = np.nan_to_num(x)
    return Image.fromarray((x * 255).astype('uint8'))

def load_model():
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    cfg = ckpt["config"]
    model = TextConditionedUNet(cfg["IN_CHANNELS"], cfg["BASE_CHANNELS"],
                                cfg["COND_DIM"], cfg["CLIP_TEXT_DIM"])
    model.load_state_dict(ckpt["ema_state"])          # EMA weights, as in the notebooks
    model.to(DEVICE).eval()
    diff = GaussianDiffusion(cfg["N_TIMESTEPS"], cfg["BETA_SCHEDULE"], DEVICE)
    return model, diff, cfg

def generate(model, diff, caption, seed, clip_model, clip_processor, img_size):
    """Encode the caption with CLIP and run one DDIM sample; returns (PIL image, seconds)."""
    t0 = time.time()
    with torch.no_grad():
        inputs = clip_processor(text=caption, return_tensors="pt",
                                padding=True, truncation=True, max_length=77).to(DEVICE)
        e = clip_model.get_text_features(**inputs)
        if not isinstance(e, torch.Tensor):
            e = e.pooler_output
        e = F.normalize(e, dim=-1)
        x = diff.sample_ddim(model, e, BASE_GUIDANCE, BASE_STEPS, seed=seed,
                             device=DEVICE, img_size=img_size, channels=3)
    return tensor_to_pil(x), time.time() - t0

def sd_generate(sd_pipe, caption, seed, height=512, width=512):
    """SD v1.5 with the Milestone 1 settings (guidance 10.0, 50 steps, negative "").

    Default 512x512; pass 64/64 for the Milestone 3 'arm 3' native-64 renders.
    """
    result = sd_pipe(prompt=caption, negative_prompt="", num_inference_steps=50,
                     guidance_scale=10.0, height=height, width=width, safety_checker=None,
                     generator=torch.Generator(device=DEVICE).manual_seed(seed))
    return result.images[0]

def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans", size)
    except OSError:
        try:
            return ImageFont.load_default(size)        # Pillow >= 9.2
        except TypeError:
            return ImageFont.load_default()

def save_comparison(idx, prompt, gt_img, ours_img, sd_img, meta_line, note=None):
    """Labeled side-by-side: ground truth | our 64x64 | SD v1.5 512x512."""
    W_P, H_P, GAP, PAD = 128, 128, 8, 6
    H_TEXT = 84 if note else 64
    n_panels = 3 if sd_img is not None else 2
    W = PAD + n_panels * W_P + (n_panels - 1) * GAP + PAD
    H = PAD + H_P + H_TEXT + PAD
    canvas = Image.new("RGB", (W, H), "white")
    panels = [("GROUND TRUTH", gt_img), ("OURS  (64x64)", ours_img)]
    if sd_img is not None:
        panels.append(("SD v1.5 (512x512)", sd_img))
    x = PAD
    for label, im in panels:
        canvas.paste(im.convert("RGB").resize((W_P, H_P), Image.BILINEAR), (x, PAD))
        ImageDraw.Draw(canvas).text((x + 2, PAD + H_P + 3), label,
                                    fill="black", font=_font(11))
        x += W_P + GAP
    d = ImageDraw.Draw(canvas)
    words = prompt.split()
    half = max(1, len(words) // 2)
    d.text((PAD, PAD + H_P + 20), '"' + ' '.join(words[:half]) + '"',
           fill="black", font=_font(13))
    if len(words) > half:
        d.text((PAD, PAD + H_P + 36), '"' + ' '.join(words[half:]) + '"',
               fill="black", font=_font(13))
    if note:
        d.text((PAD, PAD + H_P + 54), 'Illustrates: ' + note,
               fill="#444444", font=_font(11))
    d.text((PAD, H - 18), meta_line, fill="#444444", font=_font(10))
    canvas.save(os.path.join(GALLERY_DIR, f"example_{idx:02d}.png"))

# ============ main ============
def main():
    ap = argparse.ArgumentParser(
        description="Build the Milestone 4 labeled gallery (see module docstring).")
    ap.add_argument("--smoke", action="store_true",
                    help="2 baseline + 2 held-out examples for a quick sanity run")
    ap.add_argument("--skip-sd", action="store_true",
                    help="omit the SD v1.5 comparison panels")
    args = ap.parse_args()

    df_manifest = pd.read_csv(MANIFEST_PATH).drop_duplicates(subset=['image_id']).reset_index(drop=True)
    df_manifest['caption'] = df_manifest['caption'].apply(clean_caption)
    split  = int(round(len(df_manifest) * 0.90))
    df_val = df_manifest.iloc[split:].reset_index(drop=True)

    n_base = 2 if args.smoke else 16      # shared set (same as Milestones 1/2/3)
    n_held = 2 if args.smoke else 8       # held-out demos (same selection/seeds as the notebook)
    base_idx = np.linspace(0, len(df_manifest) - 1, n_base, dtype=int)
    # Held-out prompts come from the 10% validation split; drop any val rows that
    # also appear in the shared baseline set so every held-out row is genuinely new.
    val_offset = len(df_manifest) - len(df_val)
    base_rows = {int(r) for r in base_idx}
    held_pool = np.array([i for i in range(len(df_val)) if i + val_offset not in base_rows])
    held_idx = held_pool[np.linspace(0, len(held_pool) - 1, n_held, dtype=int)]
    reuse_ok = (n_base == 16)             # M2/M3 artifacts only align with the full 16

    clip_model     = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE)
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad_(False)

    model, diff, cfg = load_model()
    IMG_SIZE = cfg["IMG_SIZE"]            # 64

    sd_pipe = None
    if not args.skip_sd:
        try:
            from diffusers import StableDiffusionPipeline
            sd_pipe = StableDiffusionPipeline.from_pretrained(
                SD_MODEL_NAME,
                torch_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
                safety_checker=None).to(DEVICE)
        except Exception as e:
            print(f"NOTE: SD v1.5 unavailable ({type(e).__name__}); SD panels will be skipped")

    # Per-example note: what each row illustrates (labeled-gallery requirement)
    BASELINE_NOTES = [
        "two people; pose and hand detail",
        "sports action; multiple people; colour cue (yellow shirt)",
        "group of costumed figures; masks and stone statues",
        "indoor action scene; kitchen and food",
        "unusual scene; vehicles and climbing action",
        "single person; clothing colours; house backdrop",
        "music; instrument and playing pose",
        "vivid colour cues (red hat, purple and green bench)",
        "action in water; goggles",
        "indoor action; rock climbing",
        "snow scene; small human subject",
        "animal action; colour cue (red object)",
        "crowd; large-scale scene",
        "indoor scene; small animal and toy",
        "outdoor scene; crouched pose; small object",
        "indoor construction site; cluttered background",
    ]
    HELDOUT_NOTES = [
        "held-out prompt: people waiting in a subway station",
        "held-out prompt: photo-within-photo composition",
        "held-out prompt: outdoor action (painting letters on a wall)",
        "held-out prompt: crowd waiting on a subway platform",
        "held-out prompt: children walking; busy street scene",
        "held-out prompt: waterfront crowd; several simultaneous actions",
        "held-out prompt: rocks by a lake; two people, colour cues",
        "held-out prompt: pedestrian on a street; clothing colours (tan overcoat)",
    ]

    specs = []
    for j in range(n_base):
        row = df_manifest.iloc[base_idx[j]]
        specs.append({"kind": "baseline", "bidx": j, "prompt": row["caption"],
                     "gt": str(row["image_id"]), "seed": GLOBAL_SEED + j,
                     "reuse": os.path.join(M2_BASE_DIR, f"base_{j:02d}.png") if reuse_ok else None,
                     "sd": GLOBAL_SEED + j, "note": BASELINE_NOTES[j]})
    for k in range(n_held):
        row = df_val.iloc[held_idx[k]]
        specs.append({"kind": "held-out", "bidx": None, "prompt": row["caption"],
                     "gt": str(row["image_id"]), "seed": GLOBAL_SEED + k,
                     "reuse": None, "sd": None, "note": HELDOUT_NOTES[k]})

    metadata = []
    for idx, ex in enumerate(specs):
        gt_img = Image.open(os.path.join(CURATED_DIR, ex["gt"])).convert("RGB")

        if ex["reuse"] and os.path.exists(ex["reuse"]):
            ours_img = Image.open(ex["reuse"]).convert("RGB")
            gen_src = "reused Milestone 2 baseline gallery"
        else:
            ours_img, t = generate(model, diff, ex["prompt"], ex["seed"],
                                  clip_model, clip_processor, IMG_SIZE)
            gen_src = f"generated here ({t:.1f}s)"

        sd_img, sd_src = None, None
        if ex["sd"] is not None:
            sd_reuse = os.path.join(M3_SD_DIR, f"sd_{ex['bidx']:02d}.png") if reuse_ok else None
            if sd_reuse and os.path.exists(sd_reuse):
                sd_img = Image.open(sd_reuse).convert("RGB")
                sd_src = "reused Milestone 3 sd_baseline"
            elif sd_pipe is not None:
                sd_img = sd_generate(sd_pipe, ex["prompt"], ex["sd"])
                sd_src = "generated here (SD v1.5, Milestone 1 settings)"
            else:
                sd_src = "skipped (--skip-sd or SD v1.5 unavailable)"
        else:
            sd_src = "n/a (held-out example)"

        metadata.append({
            "index": idx, "type": ex["kind"], "prompt": ex["prompt"],
            "illustrates": ex["note"],
            "ground_truth": "data/curated/" + ex["gt"], "seed": ex["seed"],
            "checkpoint": CKPT_LABEL,
            "generation": {"model": "CLIP L/14 text-conditional DDPM (from scratch)",
                          "img_size": IMG_SIZE, "sampler": "ddim", "steps": BASE_STEPS,
                          "schedule": "cosine", "guidance": BASE_GUIDANCE, "source": gen_src},
            "sd_v1_5": ({"img_size": 512, "steps": 50, "guidance": 10.0, "seed": ex["sd"],
                         "negative_prompt": "", "source": sd_src}
                        if ex["sd"] is not None else None),
        })
        meta_line = (f"seed {ex['seed']}  |  DDIM {BASE_STEPS} steps, cosine, "
                     f"guidance {BASE_GUIDANCE}  |  {CKPT_LABEL}")
        save_comparison(idx, ex["prompt"], gt_img, ours_img, sd_img, meta_line,
                        note=ex["note"])
        print(f"[{idx + 1}/{len(specs)}] {ex['kind']:9s} {ex['prompt'][:56]}")

    with open(os.path.join(GALLERY_DIR, "gallery_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    n_sd = sum(1 for m in metadata
               if m["sd_v1_5"] and not m["sd_v1_5"]["source"].startswith("skipped"))
    print(f"\nGallery complete: {len(metadata)} examples "
          f"({n_base} baseline + {n_held} held-out), SD comparison on {n_sd}")
    print(f"-> {GALLERY_DIR}  (metadata: gallery_metadata.json)")

if __name__ == "__main__":
    main()

