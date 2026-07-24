from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_YOLO_DIR = Path(__file__).resolve().parent


class YoloTrainingConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="YOLO_TRAIN_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Data / model ---
    data_yaml: Path = _YOLO_DIR / "data.yaml"
    base_model: str = "yolo11m.pt"  # Ultralytics auto-downloads this on first use
    weights_dir: Path = _YOLO_DIR / "weights"
    runs_dir: Path = _YOLO_DIR / "runs"
    run_name: str = "placeit_yolo"

    # --- Training hyperparameters ---
    epochs: int = 100
    batch_size: int = 16
    image_size: int = 640
    patience: int = 20  # early stopping: epochs with no val improvement before stopping
    workers: int = 8
    seed: int = 42

    # --- Hardware ---
    device: str = "cuda"  # "cuda", "cpu", or "0,1" for multi-GPU
    amp: bool = True  # automatic mixed precision

    # --- Checkpointing / resume ---
    resume: bool = False
    save_period: int = 10  # save a checkpoint every N epochs, in addition to best/last

    # --- Experiment tracking ---
    use_tensorboard: bool = True
    use_wandb: bool = False
    wandb_project: str = "placeit-ai-yolo"
    wandb_api_key: str | None = Field(default=None)

    @property
    def run_dir(self) -> Path:
        return self.runs_dir / self.run_name

    @property
    def best_weights_path(self) -> Path:
        return self.run_dir / "weights" / "best.pt"

    @property
    def last_weights_path(self) -> Path:
        return self.run_dir / "weights" / "last.pt"


def get_training_config() -> YoloTrainingConfig:
    return YoloTrainingConfig()
