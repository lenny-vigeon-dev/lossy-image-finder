from pathlib import Path

from typing import Annotated, Self

from pydantic import BaseModel, Field, model_validator


class ConfigGeneral(BaseModel):
  dataset_path: Path
  models_dir: Path
  checkpoint_dir: Path
  # Where the prepared training crops are kept, about 400 MB per epoch. None = prepare them again at every training
  crops_cache_dir: Path | None = None
  batch_size: int = Field(gt=0)
  learning_rate: float = Field(gt=0, allow_inf_nan=False)
  # Also keep a running average of the generator's weights (0.9999 = roughly the last 10000 steps). None = off
  mlflow_tracking_uri: str = "http://127.0.0.1:9999"
  model_type: str | None = None
  validation_ratio: float = Field(default=0.05, gt=0, lt=1)
  use_amp: bool = True
  validation_workers: int = Field(default=4, ge=0)
  split_seed: int = 42

class Config(BaseModel):
  general: ConfigGeneral

  def to_flat_dict(self) -> dict:
    """Every config value in one flat dictionary, keyed "<section>.<field>" (both sections have a loss_weight)."""
    sections = {"general": self.general}
    flat: dict = {}
    for section_name, section in sections.items():
      for key, value in (section.model_dump(mode="json") if section is not None else {}).items():
        if isinstance(value, dict):  # Example: perceptual_loss.layer_weights.relu1_2
          flat |= {f"{section_name}.{key}.{name}": item for name, item in value.items()}
        else:
          flat[f"{section_name}.{key}"] = value
    return flat
