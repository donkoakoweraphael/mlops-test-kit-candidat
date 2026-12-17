import os
from pathlib import Path
from dotenv import load_dotenv
import yaml


default_root = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(os.getenv("APP_ROOT", "/app" if Path("/app/configs").exists() else default_root))

load_dotenv(PROJECT_ROOT / ".env")


def load_config(config_path: str | Path | None = None) -> dict:
    env_config = os.getenv("CONFIG_PATH")
    if config_path:
        path = Path(config_path)
    elif env_config:
        path = Path(env_config)
    else:
        path = PROJECT_ROOT / "configs" / "config.yaml"

    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg["mlflow"]["tracking_uri"] == "sqlite:///mlflow.db":
        cfg["mlflow"]["tracking_uri"] = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"

    return cfg
