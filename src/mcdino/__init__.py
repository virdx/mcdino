"""mcDINO: mid-fusion adaptation of DINOv3 to multichannel images."""

from mcdino.autoconfig import config_from_sample, default_config
from mcdino.config import McDINOConfig
from mcdino.model import McDINO

__version__ = "0.1.0"

__all__ = [
    "McDINO",
    "McDINOConfig",
    "__version__",
    "config_from_sample",
    "default_config",
]
