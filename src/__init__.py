"""PDF Flyers Parser - A modular application for processing PDF flyers with AI vision."""

import io
from pathlib import Path
from typing import Union

from PIL import Image

InputLike = Union[str, Path, bytes, io.BufferedIOBase, Image.Image, object]

DEFAULT_MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.0

__version__ = "1.0.0"
__author__ = "Your Name"
