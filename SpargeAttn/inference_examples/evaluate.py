import os
import glob
import cv2
import torch
import lpips
import clip
import numpy as np
import pandas as pd
from tqdm import tqdm
from torchvision import transforms
from torchmetrics.image.fid import FrechetInceptionDistance
import matplotlib.pyplot as plt

# =============================
# CONFIG
# =============================
DATA_DIR = "./videos/wan2_1-1_3b"
PROMPT_FILE = "./testing_prompts.txt"
#PROMPT_FILE = "./safe_prompts.txt"
REF_KEY = "original"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_FRAMES = None   # e.g. 64 if you want to limit memory
VIDEO_EXT = "*.mp4"

# =============================
# Load prompts
# =============================
with open(PROMPT_FILE, "r", encoding="utf-8") as f:
    PROMPTS = [line.strip() for line in f if line.strip()]

NUM_PROMPTS = len(PROMPTS)
assert NUM_PROMPTS > 0, "No prompts loaded."

# =============================
# Models
# =============================
lpips_model = lpips.LPIPS(net="alex").to(DEVICE).eval()
clip_model, preprocess = clip.load("ViT-L/14", device=DEVICE)

fid_metric = FrechetInceptionDistance(feature=2048).to(DEVICE)

to_tensor_01 = transforms.ToTensor()
to_tensor_fid = transforms.Compose([
    transforms.Resize(299),
    transforms.CenterCrop(299),
    transforms.ToTensor()
])

# =============================
# Utils
# =============================
def clip_safe_prompt(prompt, max_words=40):
    words = prompt.split()
    if len(words) <= max_words:
        return prompt
    return " ".join(words[:max_words])

def load_video_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = transforms.ToPILImage()(frame)
        frames.append(frame)
        if MAX_FRAMES and len(frames) >= MAX_FRAMES:
            break
    cap.release()
    return frames

def compute_lpips_ref(frames, ref_frames):
    scores = []
    for f, r in zip(frames, ref_frames):
        t1 = to_tensor_01(f).unsqueeze(0).to(DEVICE) * 2 - 1
        t2 = to_tensor_01(r).unsqueeze(0).to(DEVICE) * 2 - 1
        with torch.no_grad():
            scores.append(lpips_model(t1, t2).item())
    return float(np.mean(scores))

def compute_clip_sim(frames, prompt):
    imgs = torch.cat([preprocess(f).unsqueeze(0) for f in frames]).to(DEVICE)
    with torch.no_grad():
        img_emb = clip_model.encode_image(imgs)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)

        txt = clip.tokenize([prompt]).to(DEVICE)
        txt_emb = clip_model.encode_text(txt)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)

        sim = (img_emb @ txt_emb.T).mean().item()
    return sim

def compute_clip_t(frames):
    if len(frames) < 2:
        return 0.0

    embs = []
    with torch.no_grad():
        for f in frames:
            e = clip_model.encode_image(
                preprocess(f).unsqueeze(0).to(DEVICE)
            )
            e = e / e.norm(dim=-1, keepdim=True)
            embs.append(e)

    sims = [(embs[i] @ embs[i+1].T).item() for i in range(len(embs) - 1)]
    return float(np.mean(sims))

def update_fid(frames, real: bool):
    for img in frames:
        # img: PIL.Image.Image

        # 1️⃣ PIL -> Tensor [0,1], float32
        img = to_tensor_fid(img)  # Resize + CenterCrop + ToTensor
        # shape: [3, 299, 299]

        # 2️⃣ [0,1] -> [0,255] uint8
        img = (img * 255).clamp(0, 255).to(torch.uint8)

        # 3️⃣ add batch dim
        img = img.unsqueeze(0).to(DEVICE)  # [1, 3, 299, 299]

        # 4️⃣ update fid
        fid_metric.update(img, real=real)


# =============================
# Load reference videos (full)
# =============================
ref_video_paths = sorted(glob.glob(os.path.join(DATA_DIR, REF_KEY, VIDEO_EXT)))
assert len(ref_video_paths) == NUM_PROMPTS, \
    f"Full videos ({len(ref_video_paths)}) != prompts ({NUM_PROMPTS})"

ref_frames_all = [load_video_frames(v) for v in ref_video_paths]

# =============================
# Evaluation
# =============================
rows = []
method_dirs = sorted([
    d for d in os.listdir(DATA_DIR)
    if os.path.isdir(os.path.join(DATA_DIR, d))
])

for method in method_dirs:
    print(f"Processing method:{method}")
    video_paths = sorted(glob.glob(os.path.join(DATA_DIR, method, VIDEO_EXT)))
    assert len(video_paths) == NUM_PROMPTS, \
        f"{method} videos ({len(video_paths)}) != prompts ({NUM_PROMPTS})"

    if method != REF_KEY:
        fid_metric.reset()

    for idx, vid_path in enumerate(tqdm(video_paths, desc=f"Processing {method}")):
        prompt = PROMPTS[idx]
        frames = load_video_frames(vid_path)
        print(f"Length fo frames:{len(frames)}")
        safe_prompt = clip_safe_prompt(prompt)
        clip_sim = compute_clip_sim(frames, safe_prompt)
        #clip_sim = compute_clip_sim(frames, prompt)
        clip_t = compute_clip_t(frames)

        if method == REF_KEY:
            lpips_ref = 0.0
        else:
            ref_frames = ref_frames_all[idx]
            lpips_ref = compute_lpips_ref(frames, ref_frames)

            update_fid(frames, real=False)
            update_fid(ref_frames, real=True)

        rows.append({
            "method": method,
            "prompt_id": idx,
            "lpips_ref": lpips_ref,
            "clip_sim": clip_sim,
            "clip_t": clip_t
        })

    if method != REF_KEY:
        fid_value = fid_metric.compute().item()
        print(f"[FID] {method} vs full: {fid_value:.4f}")

# =============================
# Save results
# =============================
df = pd.DataFrame(rows)
df.to_csv("video_metrics_per_video.csv", index=False)

summary = df.groupby("method").agg(["mean", "std"])
# flatten MultiIndex
summary.columns = [f"{col[0]}_{col[1]}" for col in summary.columns]
summary.to_csv("video_metrics_summary.csv")

# =============================
# Trade-off plot
# =============================
plt.figure(figsize=(6, 5))
for method in summary.index:
    if method == REF_KEY:
        continue
    x = summary.loc[method, "lpips_ref_mean"]   # <- 改這裡
    y = summary.loc[method, "clip_sim_mean"]   # <- 改這裡
    plt.scatter(x, y)
    plt.text(x, y, method)

plt.xlabel("LPIPS vs Full ↓")
plt.ylabel("CLIP-SIM ↑")
plt.title("Quality–Alignment Trade-off")
plt.grid(True)
plt.tight_layout()
plt.savefig("tradeoff_clip_lpips.png", dpi=200)
plt.close()

print("✅ Evaluation finished.")
