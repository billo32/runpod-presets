# runpod-presets

Presets for the RunPod Tray menu-bar app. Each folder with a `config.yaml` is one preset;
the app downloads this repo on every start.

## config.yaml

| field | meaning |
|---|---|
| `name` | menu title |
| `image` | Docker image |
| `gpu` | GPU ids in order of preference (exact ids from the RunPod catalog) |
| `cloud` | `SECURE` (default) or `COMMUNITY` |
| `disk_gb` | container disk, default 40 |
| `ports` | e.g. `[7860/http, 22/tcp]` |
| `volume` | `type` (`global`/`network`), `id`, `path` |
| `start` | script in this folder that the pod runs; the folder is unpacked to `/opt/preset` |
| `env` | environment for the pod |
| `generate` | variables the app creates itself when missing (random 24 chars) |
| `autostop_minutes` | passed to the pod as `IDLE_MINUTES` |
| `max_hours` | hard stop (`stopAt`) |
| `links` | menu items after start; `{pod}` becomes the pod id |

`${NAME}` anywhere in the file is a secret or variable. Values are never stored here:
the app asks for them in "Секреты…" and keeps them in the macOS Keychain.
This repo is public, so never commit values, tokens or private addresses.

The pod also gets `PRESET_DIR=/opt/preset` and `PUBLIC_KEY` (your `~/.ssh/id_ed25519.pub`).
