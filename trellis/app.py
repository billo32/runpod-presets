"""Gradio UI for TRELLIS.2 (image -> textured GLB). RunPod: 0.0.0.0:7860, password-protected.
Tab "Из Ideogram" lists images that the Ideogram preset saved on the same volume."""
import inspect
import os
import random
import threading
import time
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

ROOT = Path(os.environ.get("TRELLIS_ROOT", "/workspace/trellis"))
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
IDEOGRAM_OUT = Path(os.environ.get("IDEOGRAM_OUTPUTS", "/workspace/ideogram/outputs"))
SDXL_OUT = Path(os.environ.get("SDXL_OUTPUTS", "/workspace/sdxl/outputs"))
ACTIVITY = Path(os.environ.get("IDEOGRAM_ACTIVITY", "/tmp/ideogram-activity"))

# Export presets: (faces after decimation, texture size)
PRESETS = {
    "Игровой пропс (20k, 1024)": (20_000, 1024),
    "Персонаж / крупный объект (80k, 2048)": (80_000, 2048),
    "Высокое качество (300k, 2048)": (300_000, 2048),
    "Максимум (1M, 4096)": (1_000_000, 4096),
}
RESOLUTIONS = ["512", "1024_cascade", "1536_cascade"]


def touch() -> None:
    try:
        ACTIVITY.touch()
    except OSError:
        pass


# keep the idle auto-stop away while weights download / load
_loading = True
threading.Thread(target=lambda: [touch() or time.sleep(60) for _ in iter(lambda: _loading, False)], daemon=True).start()

from trellis2.pipelines import Trellis2ImageTo3DPipeline  # noqa: E402
import o_voxel  # noqa: E402

t0 = time.time()
pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
pipe.cuda()
_loading = False
print(f"TRELLIS.2 loaded in {time.time() - t0:.0f}s", flush=True)
touch()
RUN_PARAMS = set(inspect.signature(pipe.run).parameters)
print("pipeline.run params:", sorted(RUN_PARAMS), flush=True)
LOCK = threading.Lock()


def recent_images() -> list[tuple[str, str]]:
    files = []
    for d in (IDEOGRAM_OUT, SDXL_OUT):
        if d.exists():
            files += [p for p in d.glob("*.png")]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [(str(p), f"{p.parent.parent.name}/{p.name}") for p in files[:60]]


def to_3d(image_path, preset, resolution, seed, remesh):
    touch()
    if not image_path:
        raise gr.Error("Нет картинки")
    faces, tex = PRESETS[preset]
    seed = random.randint(0, 2**31 - 1) if seed is None or seed < 0 else int(seed)
    img = Image.open(image_path).convert("RGBA")
    kwargs = {k: v for k, v in {"seed": seed, "pipeline_type": resolution}.items() if k in RUN_PARAMS}

    with LOCK:
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        mesh = pipe.run(img, **kwargs)[0]
        mesh.simplify(16_777_216)  # nvdiffrast limit
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
            attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=faces, texture_size=tex,
            remesh=bool(remesh), remesh_band=1, remesh_project=0, verbose=False)
        dt = time.time() - t
        peak = torch.cuda.max_memory_allocated() / 2**30
        torch.cuda.empty_cache()

    stem = Path(image_path).stem[:60]
    path = OUT / f"{time.strftime('%Y%m%d-%H%M%S')}_{stem}_{seed}.glb"
    glb.export(str(path), extension_webp=True)
    touch()
    info = (f"seed **{seed}** · {resolution} · ≤{faces:,} граней, текстура {tex} · {dt:.0f} s · "
            f"peak VRAM {peak:.1f} GB · {path.stat().st_size / 2**20:.1f} MB")
    return str(path), str(path), info


def pick(evt: gr.SelectData, items):
    return items[evt.index][0] if items else None


with gr.Blocks(title="TRELLIS.2 · картинка → 3D") as demo:
    gr.Markdown("## TRELLIS.2 · картинка → 3D (GLB)\n"
                "Лучше всего: один объект, однотонный фон, ракурс 3/4, ровный свет, объект целиком в кадре.")
    with gr.Row():
        with gr.Column():
            with gr.Tabs():
                with gr.Tab("Загрузить"):
                    image = gr.Image(label="Картинка", type="filepath", image_mode="RGBA")
                with gr.Tab("Из Ideogram / SDXL"):
                    refresh = gr.Button("↻ Обновить список")
                    gallery = gr.Gallery(columns=4, height=360, allow_preview=False,
                                         label="Последние картинки на volume — клик выбирает")
                    picked = gr.Textbox(visible=False)
            preset = gr.Dropdown(list(PRESETS), value=list(PRESETS)[1], label="Экспорт")
            resolution = gr.Dropdown(RESOLUTIONS, value="1024_cascade", label="Разрешение генерации")
            with gr.Row():
                seed = gr.Number(value=-1, precision=0, label="Seed (-1 = случайный)")
                remesh = gr.Checkbox(value=True, label="Remesh (чище сетка)")
            btn = gr.Button("В 3D", variant="primary")
        with gr.Column():
            model = gr.Model3D(label="Модель", clear_color=(0.15, 0.15, 0.15, 1))
            file = gr.File(label="GLB")
            info = gr.Markdown()

    gallery_state = gr.State([])
    refresh.click(lambda: (recent_images(), recent_images()), None, [gallery, gallery_state])
    demo.load(lambda: (recent_images(), recent_images()), None, [gallery, gallery_state])
    gallery.select(pick, gallery_state, picked).then(lambda p: p, picked, image)
    btn.click(to_3d, [image, preset, resolution, seed, remesh], [model, file, info], api_name="to_3d")

password = os.environ.get("UI_PASSWORD", "")
if not password:
    raise SystemExit("UI_PASSWORD is not set: refusing to expose the UI on a public proxy without auth")

demo.queue(max_size=8).launch(server_name="0.0.0.0", server_port=7860,
                              allowed_paths=[str(OUT), str(IDEOGRAM_OUT), str(SDXL_OUT)],
                              auth=("ideogram", password))
