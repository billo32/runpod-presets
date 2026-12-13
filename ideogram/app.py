"""Gradio UI for Ideogram 4.6 dev (bf16, Diffusers). RunPod: 0.0.0.0:7860 behind the HTTPS proxy, password-protected."""
import os
import random
import time
from pathlib import Path

import gradio as gr
import torch
from diffusers import Ideogram46Pipeline
from PIL import Image

REPO = os.environ.get("IDEOGRAM_REPO", "ideogram-ai/Ideogram-4.6-dev")
ROOT = Path(os.environ.get("IDEOGRAM_ROOT", "/opt/ideogram"))
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
ACTIVITY = Path(os.environ.get("IDEOGRAM_ACTIVITY", "/tmp/ideogram-activity"))
MAX_PIXELS = 4096 * 4096


def touch() -> None:
    """Mark activity for the idle auto-stop."""
    try:
        ACTIVITY.parent.mkdir(parents=True, exist_ok=True)
        ACTIVITY.touch()
    except OSError:
        pass


touch()
t0 = time.time()
pipe = Ideogram46Pipeline.from_pretrained(REPO, dtype=torch.bfloat16)
if os.environ.get("IDEOGRAM_OFFLOAD") == "1":
    pipe.enable_model_cpu_offload()
else:
    pipe.to("cuda")
print(f"Model loaded in {time.time() - t0:.0f}s", flush=True)
touch()


def snap(v: float) -> int:
    return max(256, int(v) // 16 * 16)


def generate(prompt, refs, width, height, keep_ref_size, seed):
    touch()
    if not prompt or not prompt.strip():
        raise gr.Error("Пустой промпт")

    seed = random.randint(0, 2**31 - 1) if seed is None or seed < 0 else int(seed)
    kwargs = {"generator": torch.Generator("cuda").manual_seed(seed)}

    images = [Image.open(f).convert("RGB") for f in (refs or [])]
    if images:
        kwargs["reference_images"] = [images]
    if not (images and keep_ref_size):
        w, h = snap(width), snap(height)
        if w * h > MAX_PIXELS:
            raise gr.Error(f"{w}×{h} больше лимита 4096×4096 пикселей по площади")
        kwargs.update(width=w, height=h)

    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    with torch.inference_mode():
        img = pipe(prompt, **kwargs).images[0]
    dt = time.time() - t
    peak = torch.cuda.max_memory_allocated() / 2**30

    path = OUT / f"{time.strftime('%Y%m%d-%H%M%S')}_{seed}.png"
    img.save(path)
    touch()
    info = f"seed **{seed}** · {img.width}×{img.height} · {dt:.1f} s · peak VRAM {peak:.1f} GB"
    return img, str(path), info


with gr.Blocks(title="Ideogram 4.6 dev") as demo:
    gr.Markdown("## Ideogram 4.6 dev · bf16")
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="Промпт / инструкция для правки", lines=4)
            refs = gr.File(
                label="Референсы (необязательно)",
                file_count="multiple",
                file_types=["image"],
                type="filepath",
            )
            keep = gr.Checkbox(value=True, label="С референсами: размер как у первого референса")
            with gr.Row():
                w = gr.Slider(256, 8192, value=1024, step=16, label="Ширина")
                h = gr.Slider(256, 8192, value=1024, step=16, label="Высота")
            seed = gr.Number(value=-1, precision=0, label="Seed (-1 = случайный)")
            btn = gr.Button("Сгенерировать", variant="primary")
        with gr.Column():
            out = gr.Image(label="Результат", type="pil", format="png")
            file = gr.File(label="PNG")
            info = gr.Markdown()
    btn.click(generate, [prompt, refs, w, h, keep, seed], [out, file, info], api_name="generate")

password = os.environ.get("UI_PASSWORD", "")
if not password:
    raise SystemExit("UI_PASSWORD is not set: refusing to expose the UI on a public proxy without auth")

demo.queue(max_size=8).launch(
    server_name="0.0.0.0",
    server_port=7860,
    allowed_paths=[str(OUT)],
    auth=("ideogram", password),
)
