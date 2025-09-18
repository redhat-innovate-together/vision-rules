"""PDF Flyers Parser - A modular application for processing PDF flyers with AI vision."""

from typing import Union
from pathlib import Path
from PIL import Image
import io

InputLike = Union[str, Path, bytes, io.BufferedIOBase, Image.Image, object]

DEFAULT_MAX_TOKENS = 8192
DEFAULT_TEMPERATURE = 0.0

__version__ = "1.0.0"
__author__ = "Your Name"
