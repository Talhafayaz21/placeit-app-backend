"""
YOLO11 training entrypoint for PlaceIt AI's room-object detector.

── Honest status: UNVERIFIED ──────────────────────────────────────────
This sandbox has no GPU, no torch, and no training dataset, so this
script has never actually been run. It's written against the real
`ultralytics` YOLO.train() API (which already implements most of what's
asked for internally - resume, AMP, multi-GPU, early stopping,
checkpointing, TensorBoard - this script's job is mostly to expose
those cleanly via CLI flags and pydantic-settings, not reimplement
them). Smoke-test on your GPU machine before trusting it.

── Usage ───────────────────────────────────────────────────────────────
    python -m app.ai.yolo.train --epochs 100 --batch 16 --imgsz 640 --device cuda
    python -m app.ai.yolo.train --resume                     # resumes the last run
    python -m app.ai.yolo.train --device cpu                 # forces CPU (slow, but works)
    python -m app.ai.yolo.train --device 0,1                  # multi-GPU
    python -m app.ai.yolo.train --wandb --wandb-project my-proj

── Training inside Google Colab ────────────────────────────────────────
See the "Colab" section of README_TRAINING.md for the full walkthrough;
short version:
    !pip install ultralytics
    from google.colab import drive; drive.mount('/content/drive')
    # copy this app/ai/yolo/ folder (and your dataset/) into Drive or
    # clone your repo, then:
    !python -m app.ai.yolo.train --epochs 100 --device cuda
    # best.pt lands in runs/placeit_yolo/weights/best.pt - copy it back
    # to your repo's app/ai/yolo/weights/ before deploying.
"""

import argparse

from app.ai.yolo.config import YoloTrainingConfig, get_training_config
from app.ai.yolo.utils import get_logger, resolve_device

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    defaults = get_training_config()
    parser = argparse.ArgumentParser(description="Train PlaceIt AI's YOLO11 room-object detector.")

    parser.add_argument("--data", type=str, default=str(defaults.data_yaml), help="Path to data.yaml")
    parser.add_argument("--model", type=str, default=defaults.base_model, help="Base checkpoint to fine-tune from")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch", type=int, default=defaults.batch_size)
    parser.add_argument("--imgsz", type=int, default=defaults.image_size)
    parser.add_argument("--patience", type=int, default=defaults.patience, help="Early stopping patience (epochs)")
    parser.add_argument("--workers", type=int, default=defaults.workers)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", type=str, default=defaults.device, help="'cuda', 'cpu', or '0,1' for multi-GPU")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    parser.add_argument("--resume", action="store_true", help="Resume from the last checkpoint")
    parser.add_argument("--save-period", type=int, default=defaults.save_period)
    parser.add_argument("--run-name", type=str, default=defaults.run_name)
    parser.add_argument("--no-tensorboard", action="store_true")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", type=str, default=defaults.wandb_project)

    return parser.parse_args()


def build_config_from_args(args: argparse.Namespace) -> YoloTrainingConfig:
    return YoloTrainingConfig(
        data_yaml=args.data,
        base_model=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        image_size=args.imgsz,
        patience=args.patience,
        workers=args.workers,
        seed=args.seed,
        device=args.device,
        amp=not args.no_amp,
        resume=args.resume,
        save_period=args.save_period,
        run_name=args.run_name,
        use_tensorboard=not args.no_tensorboard,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
    )


def train(config: YoloTrainingConfig) -> str:
    """Runs training and returns the path to best.pt. Raises on any
    failure rather than swallowing it - a training run that silently
    fails partway through is worse than a loud crash."""
    from ultralytics import YOLO

    device = resolve_device(config.device)
    logger.info("Starting training run '%s' on device '%s'", config.run_name, device)
    logger.info(
        "epochs=%d batch=%d imgsz=%d patience=%d amp=%s resume=%s",
        config.epochs, config.batch_size, config.image_size, config.patience, config.amp, config.resume,
    )

    if config.use_wandb:
        _init_wandb(config)

    model_source = str(config.last_weights_path) if config.resume and config.last_weights_path.exists() else config.base_model
    if config.resume and not config.last_weights_path.exists():
        logger.warning(
            "--resume was set but no checkpoint found at %s - starting a fresh run instead.",
            config.last_weights_path,
        )

    model = YOLO(model_source)

    try:
        model.train(
            data=str(config.data_yaml),
            epochs=config.epochs,
            batch=config.batch_size,
            imgsz=config.image_size,
            device=device,
            amp=config.amp,
            patience=config.patience,  # early stopping
            workers=config.workers,
            seed=config.seed,
            resume=config.resume,
            save_period=config.save_period,  # periodic checkpoint saving
            project=str(config.runs_dir),
            name=config.run_name,
            exist_ok=True,
            plots=True,
            # Ultralytics writes TensorBoard event files into the run dir
            # automatically whenever tensorboard is importable - no
            # separate flag needed; `use_tensorboard=False` just means
            # "don't bother telling the user where to find them" below.
        )
    except Exception:
        logger.exception("Training run '%s' failed.", config.run_name)
        raise

    if config.use_tensorboard:
        logger.info("TensorBoard logs: tensorboard --logdir %s", config.run_dir)

    best_path = config.best_weights_path
    if not best_path.exists():
        raise RuntimeError(
            f"Training finished but no best.pt was found at {best_path} - check the run's logs."
        )

    logger.info("Training complete. Best weights: %s", best_path)
    return str(best_path)


def _init_wandb(config: YoloTrainingConfig) -> None:
    """WandB is optional per the requirements - imported here (not at
    module level) so this script runs fine without wandb installed
    unless --wandb is explicitly passed."""
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "‑-wandb was passed but the `wandb` package isn't installed. "
            "Install it with `pip install wandb` or omit --wandb."
        ) from exc

    if config.wandb_api_key:
        wandb.login(key=config.wandb_api_key)
    wandb.init(project=config.wandb_project, name=config.run_name, config=config.model_dump())
    # Ultralytics auto-detects an active wandb run and logs metrics to it
    # automatically - no further wiring needed here.


def main() -> None:
    args = parse_args()
    config = build_config_from_args(args)
    train(config)


if __name__ == "__main__":
    main()
