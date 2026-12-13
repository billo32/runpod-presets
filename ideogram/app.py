"""Gradio UI for Ideogram 4.6 dev (bf16, Diffusers). RunPod: 0.0.0.0:7860 behind the HTTPS proxy, password-protected."""
import os
import random
import shutil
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
LORA_DIR = ROOT / "loras"
LORA_DIR.mkdir(parents=True, exist_ok=True)
NO_LORA = "(нет)"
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


# ---------- LoRA ----------
_loaded: set[str] = set()   # adapter names already loaded into the transformer
_active: str | None = None


def lora_names() -> list[str]:
    return [NO_LORA] + sorted(f.stem for f in LORA_DIR.glob("*.safetensors"))


def _adapter(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name)


def apply_lora(name: str | None, scale: float) -> str:
    """Load (once) and activate one LoRA, or disable LoRAs. Returns a short status string."""
    global _active
    if not name or name == NO_LORA:
        if _active is not None:
            (pipe.disable_lora if hasattr(pipe, "disable_lora") else pipe.transformer.disable_lora)()
            _active = None
        return ""
    path = LORA_DIR / f"{name}.safetensors"
    if not path.exists():
        raise gr.Error(f"LoRA не найдена: {path.name}")
    a = _adapter(name)
    if a not in _loaded:
        t = time.time()
        try:
            if hasattr(pipe, "load_lora_weights"):
                pipe.load_lora_weights(str(path), adapter_name=a)
            else:  # pipeline without the LoRA mixin: load straight into the transformer (PEFT)
                pipe.transformer.load_lora_adapter(str(path), adapter_name=a, prefix=None)
        except Exception as e:  # typically: keys don't match (LoRA for another model / version)
            raise gr.Error(f"LoRA {name} не подходит к этой модели: {type(e).__name__}: {str(e)[:300]}")
        _loaded.add(a)
        print(f"LoRA {name} loaded in {time.time() - t:.1f}s", flush=True)
    if hasattr(pipe, "set_adapters"):
        if hasattr(pipe, "enable_lora"):
            pipe.enable_lora()
        pipe.set_adapters([a], adapter_weights=[float(scale)])
    else:
        pipe.transformer.enable_lora()
        pipe.transformer.set_adapters([a], weights=[float(scale)])
    _active = a
    return f" · LoRA {name} ×{scale:g}"


def upload_lora(files):
    """Copy uploaded .safetensors into the LoRA folder on the volume."""
    for f in files or []:
        src = Path(f)
        if src.suffix != ".safetensors":
            raise gr.Error(f"{src.name}: нужен .safetensors")
        shutil.copy(src, LORA_DIR / src.name)
    names = lora_names()
    return gr.update(choices=names, value=Path(files[-1]).stem if files else None), None


def snap(v: float) -> int:
    return max(256, int(v) // 16 * 16)


def generate(prompt, refs, width, height, keep_ref_size, seed, lora=NO_LORA, lora_scale=0.8):
    touch()
    if not prompt or not prompt.strip():
        raise gr.Error("Пустой промпт")
    lora_info = apply_lora(lora, lora_scale)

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
    info = f"seed **{seed}** · {img.width}×{img.height} · {dt:.1f} s · peak VRAM {peak:.1f} GB{lora_info}"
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
            with gr.Accordion("LoRA", open=False):
                with gr.Row():
                    lora = gr.Dropdown(lora_names(), value=NO_LORA, label="LoRA", scale=3)
                    refresh = gr.Button("↻", scale=0, min_width=40)
                lora_scale = gr.Slider(0, 1.5, value=0.8, step=0.05, label="Сила LoRA")
                lora_up = gr.File(label="Загрузить .safetensors на volume", file_count="multiple",
                                  file_types=[".safetensors"], type="filepath")
            btn = gr.Button("Сгенерировать", variant="primary")
        with gr.Column():
            out = gr.Image(label="Результат", type="pil", format="png")
            file = gr.File(label="PNG")
            info = gr.Markdown()
    btn.click(generate, [prompt, refs, w, h, keep, seed, lora, lora_scale], [out, file, info], api_name="generate")
    refresh.click(lambda: gr.update(choices=lora_names()), None, lora, api_name="loras")
    lora_up.upload(upload_lora, lora_up, [lora, lora_up], api_name=False)

password = os.environ.get("UI_PASSWORD", "")
if not password:
    raise SystemExit("UI_PASSWORD is not set: refusing to expose the UI on a public proxy without auth")

demo.queue(max_size=8).launch(
    server_name="0.0.0.0",
    server_port=7860,
    allowed_paths=[str(OUT)],
    auth=("ideogram", password),
)
