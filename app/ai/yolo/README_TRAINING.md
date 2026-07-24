# PlaceIt AI — YOLO11 Training Pipeline

## Honest status

Every file below is real, complete code against the actual `ultralytics`
API — not pseudocode. But this sandbox has no GPU, no `torch`, and no
training dataset, so **nothing that touches a real model has been run**.
What *was* verified here (see `tests/test_yolo_*.py`, 24 tests, all
passing): `data.yaml`'s class list matches `DetectableClass` exactly,
config parsing, image drawing/I/O, device-resolution CPU fast-path,
F1 computation, export format validation, and class-name mapping. Treat
`train.py`, `predict.py`, `evaluate.py`, and `export.py` as correct
first drafts to smoke-test on your GPU machine, not proven-working code.

## File-by-file

| File | Purpose |
|---|---|
| `data.yaml` | Dataset config: image/label paths, class list. Class names are enforced (via `tests/test_yolo_utils.py`) to match `app/schemas/ai/detection.py`'s `DetectableClass` enum exactly — a mismatch here silently drops detections in `detector.py`. |
| `config.py` | `YoloTrainingConfig` (pydantic-settings) — every hyperparameter has an env-var-overridable default, so `train.py`'s CLI flags and production config don't drift apart. |
| `utils.py` | Shared logging setup, `resolve_device()` (CUDA→CPU fallback), image load/save (BGR↔RGB handled once, here), and `draw_detections()` for visualization. |
| `train.py` | CLI training entrypoint. Wraps `ultralytics.YOLO.train()`, which already implements resume/AMP/multi-GPU/early-stopping/checkpointing/TensorBoard internally — this file's job is clean CLI/config plumbing, not reimplementing those. |
| `predict.py` | Loads a checkpoint, runs inference on a file or folder, draws boxes, saves annotated images, and emits JSON. |
| `evaluate.py` | Runs `ultralytics`' validator and extracts precision/recall/mAP50/mAP50-95/F1/confusion matrix into a clean JSON report. |
| `export.py` | Exports to TorchScript/ONNX/TensorRT/CoreML/OpenVINO via `YOLO.export()`, with upfront validation (e.g. rejects TensorRT on a CPU-only device before wasting time). |
| `detector.py` | The production inference class imported by the FastAPI backend: `YoloDetector().detect(image)` / `.track(image)` (ByteTrack) / `.benchmark(image)`. This is the only file here that the rest of the app (`app/services/room_scan_service.py`) actually depends on — everything else is offline tooling. |
| `dataset/` | Expected layout: `dataset/images/{train,val,test}/*.jpg` + `dataset/labels/{train,val,test}/*.txt` (YOLO format). Empty in this repo — populate with your own annotated room photos. |
| `weights/` | Where `best.pt` goes after training. Empty in this repo (checkpoints are gitignored — see the root `.gitignore`). |

## Setup

```bash
pip install -r requirements.txt -r requirements-ai.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

## Training

```bash
python -m app.ai.yolo.train --epochs 100 --batch 16 --imgsz 640 --device cuda
```

Common variations:
```bash
python -m app.ai.yolo.train --device cpu                # CPU fallback (slow, but works)
python -m app.ai.yolo.train --device 0,1                 # multi-GPU
python -m app.ai.yolo.train --resume                      # resume the last run
python -m app.ai.yolo.train --wandb --wandb-project my-proj
```

Checkpoints land in `app/ai/yolo/runs/placeit_yolo/weights/{best,last}.pt`.
TensorBoard: `tensorboard --logdir app/ai/yolo/runs/placeit_yolo`.

## Training inside Google Colab

1. New Colab notebook → Runtime → Change runtime type → **GPU** (T4 is fine to start).
2. Mount Drive (so your dataset and checkpoints survive when the runtime recycles):
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. Get the code onto the Colab instance — either clone your repo, or just upload
   this `app/ai/yolo/` folder plus a `dataset/` folder into
   `/content/drive/MyDrive/placeit-ai/`.
4. Install dependencies:
   ```python
   !pip install ultralytics tensorboard pyyaml
   ```
5. Point `data.yaml`'s `path:` at your Drive dataset location if it's not
   sitting next to `data.yaml` anymore, then train:
   ```python
   %cd /content/drive/MyDrive/placeit-ai
   !python -m app.ai.yolo.train --epochs 100 --device cuda --data app/ai/yolo/data.yaml
   ```
6. When training finishes, `best.pt` is under
   `app/ai/yolo/runs/placeit_yolo/weights/best.pt` — already on Drive if you
   worked from there, so it survives the Colab session ending. Otherwise,
   copy it out manually before the runtime disconnects:
   ```python
   !cp app/ai/yolo/runs/placeit_yolo/weights/best.pt /content/drive/MyDrive/
   ```

## Deploying your trained `best.pt`

Two places reference the model weights:

1. **`config.py`**'s `base_model` field (default `"yolo11m.pt"`) — this is
   what `train.py` fine-tunes *from*. Leave this alone; it's the starting
   point for training, not what you deploy.
2. **The deployed backend** reads `Settings.YOLO_WEIGHTS_PATH`
   (`app/core/config.py`, default `"app/ai/yolo/weights/best.pt"`) —
   **this is the one used by the API**. After training, copy your weights
   into the weights folder:
   ```bash
   cp app/ai/yolo/runs/placeit_yolo/weights/best.pt app/ai/yolo/weights/best.pt
   ```
   Alternatively, you can customize the path by setting `YOLO_WEIGHTS_PATH`
   in your `.env` file to point anywhere else.

No code changes are needed — `YoloDetector.__init__` reads whatever path
`YOLO_WEIGHTS_PATH` points to.

## Deploying inside FastAPI

Already wired up: `app/services/room_scan_service.py` constructs a
`YoloDetector` lazily (on first request, not at import time) and caches
it on a process-level singleton (`get_room_scan_service()`), so the
~100–500ms cost of loading the checkpoint onto the GPU happens once per
process, not once per request. The AI router (once built — see the
open item at the end of this doc) calls
`get_room_scan_service().scan(image)` per incoming frame.

Practical deployment notes:
- Run the API process on the GPU machine (or a machine with access to
  one) — `AI_DEVICE=cuda` in `.env`.
- If you deploy the AI endpoints separately from the rest of the API
  (recommended once traffic grows — GPU inference and CRUD traffic have
  very different scaling needs), keep `app/ai/`, `app/services/room_scan_service.py`
  et al. together in that deployment and route `/api/v1/ai/*` to it via
  your load balancer/API gateway, while the rest of `app/routers/*` stays
  on cheaper CPU-only instances.
- Warm the model at process startup (call `get_room_scan_service().detector`
  once in a FastAPI `startup` event) rather than waiting for the first
  request, so your first real user doesn't pay the checkpoint-load latency.

## How Flutter calls this

The Flutter app's `ARCameraScreen` (see the Flutter project delivered
earlier) captures a frame, sends it as `multipart/form-data` to
`POST /api/v1/ai/scan-room` (once that router exists — see below) along
with a `session_id`, and gets back a `RoomScanResult` JSON payload
(detected furniture with bounding boxes + confidence + track IDs,
segmentation masks, and room dimensions). The app renders bounding
boxes/AR overlays from that response and calls `POST /api/v1/ai/place`
with a chosen product ID and desired position to get back the 4×4
transform matrix (`app/schemas/ai/placement.py`'s `PlacementResult.transform_matrix`)
to apply to the 3D model in its AR scene.

## What's still open

The AI router (`app/routers/ai.py`) wiring `POST /ai/scan-room`,
`/detect`, `/segment`, `/depth`, `/recommend`, `/place`, `/save-design`
to `RoomScanService` / `PlacementService` / `RecommendationService`
hasn't been built yet in this pass — say the word and it's next.
