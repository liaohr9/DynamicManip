from omegaconf import OmegaConf
import hydra
import logging
import os
import pathlib
import sys

# Ensure dynamic-augmentation layout is discoverable when running as a script
_THIS_DIR = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
_SRC_ROOT = _REPO_ROOT / "dynamic-augmentation"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

_curobo_log_level = str(os.getenv("DYNAMICAUG_CUROBO_LOG_LEVEL", "") or "").strip().lower()
if _curobo_log_level:
    logging.getLogger("curobo").setLevel(getattr(logging, _curobo_log_level.upper(), logging.ERROR))

from dynamicaug_core import DynamicAug


_CONFIG_PATH = _SRC_ROOT / "config"


@hydra.main(
    version_base=None,
    config_path=str(_CONFIG_PATH)
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)

    cls = hydra.utils.get_class(cfg._target_)
    generator: DynamicAug = cls(cfg)
    generator.generate_demo()


if __name__ == "__main__":
    main()
