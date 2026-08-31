import logging
import sys

import hydra
from omegaconf import DictConfig
from rom.pipeline import run_pipeline

logging.captureWarnings(True)

@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    try:
        run_pipeline(cfg=cfg)
    except Exception:
        logging.getLogger(__name__).exception("Job failed")

if __name__ == "__main__":
    main()