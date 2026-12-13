"""Gradio UI for SDXL checkpoints (Juggernaut XL, RealVisXL, ...): txt2img, img2img, LoRA.
RunPod: 0.0.0.0:7860 behind the HTTPS proxy, password-protected."""
import os
import random
import shutil
import time
from pathlib import Path

import gradio as gr
import torch
from diffusers import (DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler,
                       StableDiffusionXLImg2ImgPipeline, StableDiffusionXLPipeline)
from PIL import Image

ROOT = Path(os.environ.get("SDXL_ROOT", "/workspace/sdxl"))
MODELS = ROOT / "models"
LORA_DIR = ROOT / "loras"
OUT = ROOT / "outputs"
for d in (OUT, LORA_DIR):
    d.mkdir(parents=True, exist_ok=True)
ACTIVITY = Path(os.environ.get("IDEOGRAM_ACTIVITY", "/tmp/ideogram-activity"))
NO_LORA = "(нет)"
SAMPLERS = ["DPM++ 2M Karras", "DPM++ SDE Karras", "Euler a"]


def touch() -> None:
    try:
        ACTIVITY.touch()
    except OSError:
        pass


def model_names() -> list[str]:
    return sorted(d.name for d in MODELS.iterdir() if (d / ".complete").exists())


def lora_names() -> list[str]:
    return [NO_LORA] + sorted(f.stem for f in LORA_DIR.glob("*.safetensors"))


# ---------- models: one active on GPU, the rest parked in CPU RAM ----------
_pipes: dict[str, StableDiffusionXLPipeline] = {}
_active: str | None = None
_lora: dict[str, str | None] = {}  # model -> active adapter


def get_pipe(name: str) -> StableDiffusionXLPipeline:
    global _active
    if name not in _pipes:
        d = MODELS / name
        ckpt = next(d.glob("*.safetensors"))
        t = time.time()
        _pipes[name] = StableDiffusionXLPipeline.from_single_file(
            str(ckpt), config=str(d / "config"), torch_dtype=torch.float16, local_files_only=True)
        _lora[name] = None
        print(f"{name} loaded in {time.time() - t:.0f}s", flush=True)
    if _active != name:
        if _active:
            _pipes[_active].to("cpu")
            torch.cuda.empty_cache()
        _pipes[name].to("cuda")
        _active = name
    return _pipes[name]


def set_sampler(pipe, sampler: str):
    cfg = pipe.scheduler.config
    if sampler == "Euler a":
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(cfg)
    else:
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            cfg, use_karras_sigmas=True,
            algorithm_type="sde-dpmsolver++" if "SDE" in sampler else "dpmsolver++")


def apply_lora(model: str, pipe, name: str, scale: float) -> str:
    if not name or name == NO_LORA:
        if _lora.get(model):
            pipe.disable_lora()
            _lora[model] = None
        return ""
    a = "".join(c if c.isalnum() else "_" for c in name)
    if a not in (pipe.get_list_adapters().get("unet", []) if hasattr(pipe, "get_list_adapters") else []):
        try:
            pipe.load_lora_weights(str(LORA_DIR / f"{name}.safetensors"), adapter_name=a)
        except Exception as e:
            raise gr.Error(f"LoRA {name} не подходит к SDXL: {type(e).__name__}: {str(e)[:300]}")
    pipe.enable_lora()
    pipe.set_adapters([a], adapter_weights=[float(scale)])
    _lora[model] = a
    return f" · LoRA {name} ×{scale:g}"


def snap(v: float) -> int:
    return max(512, int(v) // 8 * 8)


def generate(prompt, negative, model, width, height, steps, cfg, sampler, seed, count,
             init_image=None, strength=0.35, lora=NO_LORA, lora_scale=0.8):
    touch()
    if not prompt or not prompt.strip():
        raise gr.Error("Пустой промпт")
    if not model:
        raise gr.Error("Нет моделей на volume")
    pipe = get_pipe(model)
    set_sampler(pipe, sampler)
    lora_info = apply_lora(model, pipe, lora, lora_scale)

    seed = random.randint(0, 2**31 - 1) if seed is None or seed < 0 else int(seed)
    n = max(1, min(4, int(count)))
    gens = [torch.Generator("cuda").manual_seed(seed + i) for i in range(n)]
    common = dict(prompt=prompt, negative_prompt=negative or None, num_inference_steps=int(steps),
                  guidance_scale=float(cfg), generator=gens, num_images_per_prompt=n)

    t = time.time()
    with torch.inference_mode():
        if init_image:
            img0 = Image.open(init_image).convert("RGB")
            w, h = snap(img0.width), snap(img0.height)
            i2i = StableDiffusionXLImg2ImgPipeline.from_pipe(pipe)
            images = i2i(image=img0.resize((w, h)), strength=float(strength), **common).images
        else:
            images = pipe(width=snap(width), height=snap(height), **common).images
    dt = time.time() - t

    paths = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for i, img in enumerate(images):
        p = OUT / f"{stamp}_{model}_{seed + i}.png"
        img.save(p)
        paths.append(str(p))
    touch()
    mode = f"img2img {strength:g}" if init_image else f"{images[0].width}×{images[0].height}"
    return paths, paths, f"{model} · seed **{seed}** · {mode} · {sampler} {int(steps)} шагов · {dt:.1f} s{lora_info}"


def upload_lora(files):
    for f in files or []:
        src = Path(f)
        if src.suffix != ".safetensors":
            raise gr.Error(f"{src.name}: нужен .safetensors")
        shutil.copy(src, LORA_DIR / src.name)
    return gr.update(choices=lora_names(), value=Path(files[-1]).stem if files else None), None


names = model_names()
touch()
if names:
    get_pipe(names[0])  # warm up the first model

with gr.Blocks(title="SDXL") as demo:
    gr.Markdown("## SDXL · " + ", ".join(names))
    with gr.Row():
        with gr.Column():
            model = gr.Dropdown(names, value=names[0] if names else None, label="Модель")
            prompt = gr.Textbox(label="Промпт", lines=4)
            negative = gr.Textbox(label="Negative prompt", lines=2,
                                  value="lowres, blurry, deformed hands, extra fingers, bad anatomy, watermark, text")
            with gr.Row():
                w = gr.Slider(512, 2048, value=832, step=8, label="Ширина")
                h = gr.Slider(512, 2048, value=1216, step=8, label="Высота")
            with gr.Row():
                steps = gr.Slider(10, 60, value=30, step=1, label="Шаги")
                cfg = gr.Slider(1, 12, value=5, step=0.5, label="CFG")
            with gr.Row():
                sampler = gr.Dropdown(SAMPLERS, value=SAMPLERS[0], label="Сэмплер")
                count = gr.Slider(1, 4, value=1, step=1, label="Сколько")
            seed = gr.Number(value=-1, precision=0, label="Seed (-1 = случайный)")
            with gr.Accordion("img2img / доводка (например, картинки из Ideogram)", open=False):
                init = gr.Image(label="Исходная картинка", type="filepath")
                strength = gr.Slider(0.05, 1, value=0.35, step=0.05,
                                     label="Сила изменений (0.25–0.4 = сохранить композицию)")
            with gr.Accordion("LoRA (SDXL)", open=False):
                with gr.Row():
                    lora = gr.Dropdown(lora_names(), value=NO_LORA, label="LoRA", scale=3)
                    refresh = gr.Button("↻", scale=0, min_width=40)
                lora_scale = gr.Slider(0, 1.5, value=0.8, step=0.05, label="Сила LoRA")
                lora_up = gr.File(label="Загрузить .safetensors", file_count="multiple",
                                  file_types=[".safetensors"], type="filepath")
            btn = gr.Button("Сгенерировать", variant="primary")
        with gr.Column():
            gallery = gr.Gallery(label="Результат", columns=2, format="png")
            files = gr.File(label="PNG", file_count="multiple")
            info = gr.Markdown()
    btn.click(generate, [prompt, negative, model, w, h, steps, cfg, sampler, seed, count,
                         init, strength, lora, lora_scale], [gallery, files, info], api_name="generate")
    refresh.click(lambda: gr.update(choices=lora_names()), None, lora, api_name="loras")
    lora_up.upload(upload_lora, lora_up, [lora, lora_up], api_name=False)

password = os.environ.get("UI_PASSWORD", "")
if not password:
    raise SystemExit("UI_PASSWORD is not set: refusing to expose the UI on a public proxy without auth")

demo.queue(max_size=8).launch(server_name="0.0.0.0", server_port=7860,
                              allowed_paths=[str(OUT)], auth=("ideogram", password))
