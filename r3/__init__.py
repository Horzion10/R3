"""R3: Retrieve, Rerank, and Read for Training-Free High-Resolution VQA."""

from .config import R3Config, load_config
from .pipeline import R3Pipeline

__all__ = ["R3Config", "R3Pipeline", "load_config"]
