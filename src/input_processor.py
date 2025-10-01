import base64
import html
import io
from io import BytesIO
from pathlib import Path
from typing import Optional

import pypdfium2
from PIL import Image
from PIL.ImageOps import exif_transpose
from pillow_heif import register_heif_opener  # type: ignore
from tqdm import tqdm

from src import InputLike
from src.db import (
    from_uri as db_from_uri,
)
from src.db import (
    get_blob_store,
)
from src.db import (
    is_supported_uri as db_is_supported_uri,
)
from src.db import (
    to_uri as db_to_uri,
)

register_heif_opener()  # type: ignore

PDF_MAGIC = b"%PDF-"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
# HEIC/HEIF detection: ISO Base Media File Format with specific brands
HEIF_BRANDS = (b"ftypheic", b"ftypheif", b"ftyphevc", b"ftypmif1", b"ftypmsf1")


_BLOB_STORE = get_blob_store()


def _to_uri(fid: str) -> str:
    return db_to_uri(fid)


def _from_uri(uri: str) -> str:
    return db_from_uri(uri)


class InputProcessor:

    @staticmethod
    def _is_streamlit_upload(obj) -> bool:
        return (
            hasattr(obj, "getvalue") and hasattr(obj, "name") and hasattr(obj, "size")
        )

    @staticmethod
    def _read_any(src: InputLike) -> tuple[bytes, Optional[str]]:
        if isinstance(src, Image.Image):
            im = exif_transpose(src)
            if im.mode in ("RGBA", "LA") or ("transparency" in im.info):
                fmt, im2 = "PNG", im.convert("RGBA")
                name = "image.png"
            else:
                fmt, im2 = "JPEG", im.convert("RGB")
                name = "image.jpg"
            buf = BytesIO()
            im2.save(buf, format=fmt, quality=95, optimize=True)
            buf.seek(0)
            return buf.read(), name

        if isinstance(src, bytes):
            return src, None

        if isinstance(src, Path):
            return src.read_bytes(), src.name

        if isinstance(src, str):
            s = src.strip()
            if db_is_supported_uri(s):
                data, name, _mime = _BLOB_STORE.get(_from_uri(s))
                return data, name
            p = Path(s)
            return p.read_bytes(), p.name

        if InputProcessor._is_streamlit_upload(src):
            return bytes(src.getvalue()), getattr(src, "name", "upload")

        if hasattr(src, "read"):
            try:
                pos = src.tell()
            except Exception:
                pos = None
            data = src.read()
            if pos is not None and hasattr(src, "seek"):
                src.seek(pos)
            name = getattr(src, "name", None)
            if isinstance(name, str):
                name = Path(name).name
            return data, name

        raise TypeError(f"Unsupported input type: {type(src)}")

    @staticmethod
    def _infer_ext(data: bytes, fallback: str = "bin") -> str:
        if data.startswith(PDF_MAGIC):
            return "pdf"
        if data.startswith(PNG_MAGIC):
            return "png"
        if data.startswith(JPEG_MAGIC):
            return "jpg"
        # Simple HEIC/HEIF brand sniffing within the first 16 bytes
        header = data[:16]
        if any(brand in header for brand in HEIF_BRANDS):
            return "heic"
        return fallback

    @staticmethod
    def _ensure_name(
        name_hint: Optional[str], data: bytes, default_stem: str = "document"
    ) -> str:
        ext = InputProcessor._infer_ext(data)
        name = (name_hint or f"{default_stem}.{ext}").strip()
        if "." not in Path(name).name:
            return f"{name}.{ext}"
        cur = Path(name).suffix.lower().lstrip(".")
        if cur not in {"pdf", "png", "jpg", "jpeg", "heic", "heif"}:
            return f"{Path(name).stem}.{ext}"
        if ext == "jpg" and cur == "jpeg":
            return name
        if ext in {"pdf", "png", "jpg"} and cur not in {ext, "jpeg"}:
            return f"{Path(name).stem}.{ext}"
        return name

    @staticmethod
    def _mime_for_ext(ext: str) -> str:
        return {
            "pdf": "application/pdf",
            "png": "image/png",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "heic": "image/heic",
            "heif": "image/heif",
        }.get(ext.lower(), "application/octet-stream")

    # --------------------
    # Persistence API (SQLite)
    # --------------------

    @staticmethod
    def persist_input(src: InputLike) -> str:
        data, name_hint = InputProcessor._read_any(src)
        name = InputProcessor._ensure_name(name_hint, data)
        ext = Path(name).suffix.lstrip(".")
        mime = InputProcessor._mime_for_ext(ext)
        fid = _BLOB_STORE.insert(data, name, mime)
        return _to_uri(fid)

    @staticmethod
    def save_image_to_db(image: Image.Image, stem: str = "page") -> str:
        im = exif_transpose(image).convert("RGB")
        buf = BytesIO()
        im.save(buf, format="PNG", optimize=True)
        buf.seek(0)
        name = f"{stem}.png"
        fid = _BLOB_STORE.insert(buf.getvalue(), name, "image/png")
        return _to_uri(fid)

    @staticmethod
    def uri_to_bytes(uri: str) -> bytes:
        return _BLOB_STORE.get(_from_uri(uri))[0]

    @staticmethod
    def uri_to_base64(uri: str) -> str:
        return base64.b64encode(InputProcessor.uri_to_bytes(uri)).decode("utf-8")

    @staticmethod
    def _resize_for_vlm(image: Image.Image, max_dimension: int = 2048) -> Image.Image:
        """
        Resize image to optimal size for VLM processing.

        Most VLMs work best with images where the longest side is 1024-2048 pixels.
        Larger images get downsampled by the model, potentially losing important details
        and causing hallucinations.

        Args:
            image: PIL Image to resize
            max_dimension: Maximum size for longest side (default: 2048)

        Returns:
            Resized image if needed, original if already smaller
        """
        width, height = image.size
        longest_side = max(width, height)

        # Only resize if image is larger than max_dimension
        if longest_side <= max_dimension:
            return image

        # Calculate new dimensions maintaining aspect ratio
        if width > height:
            new_width = max_dimension
            new_height = int(height * (max_dimension / width))
        else:
            new_height = max_dimension
            new_width = int(width * (max_dimension / height))

        # Use LANCZOS for high-quality downsampling (preserves text readability)
        return image.resize((new_width, new_height), Image.Resampling.LANCZOS)

    @staticmethod
    def to_image(src: InputLike, scale: float = 1.5, max_dimension: int = 2048) -> Image.Image:
        """
        Convert input to PIL Image with VLM-optimized sizing.

        Args:
            src: Input source (file, bytes, URI, etc.)
            scale: PDF rendering scale (default: 1.5, reduced from 2.0)
            max_dimension: Maximum dimension for VLM optimization (default: 2048)

        Returns:
            PIL Image, resized for optimal VLM processing if needed
        """
        data, _ = InputProcessor._read_any(src)
        if data.startswith(PDF_MAGIC):
            # Render PDF pages
            pdf = pypdfium2.PdfDocument(data)
            pages: list[Image.Image] = [
                page.render(scale=scale).to_pil().convert("RGB")
                for page in tqdm(pdf, desc="Rendering PDF pages", unit="page")
            ]
            if not pages:
                raise ValueError("PDF has no renderable pages")

            # Merge all pages vertically into a single image
            widths = [im.width for im in pages]
            heights = [im.height for im in pages]
            total_height = sum(heights)
            max_width = max(widths)

            merged = Image.new("RGB", (max_width, total_height), color=(255, 255, 255))
            y_offset = 0
            for im in pages:
                # If page is narrower than max width, paste centered with white margins
                x_offset = (max_width - im.width) // 2
                merged.paste(im, (x_offset, y_offset))
                y_offset += im.height

            # Resize merged PDF for VLM optimization
            return InputProcessor._resize_for_vlm(merged, max_dimension)
        else:
            # Open image file (PNG, JPEG, HEIC, etc.)
            image = Image.open(io.BytesIO(data)).convert("RGB")
            # Resize for VLM optimization (critical for large PNG/JPEG files!)
            return InputProcessor._resize_for_vlm(image, max_dimension)

    @staticmethod
    def to_image_uri(src: InputLike, session_id: str, *, scale: float = 1.5, max_dimension: int = 2048) -> str:
        """
        Convert input to image URI with VLM optimization.

        Args:
            src: Input source
            session_id: Session identifier for naming
            scale: PDF rendering scale (default: 1.5)
            max_dimension: Maximum dimension for VLM optimization (default: 2048)

        Returns:
            Database URI for the processed image
        """
        image = InputProcessor.to_image(src, scale=scale, max_dimension=max_dimension)
        uri = InputProcessor.save_image_to_db(image, stem=f"p-{session_id}")
        if not uri:
            raise RuntimeError("Failed to persist image to database")
        return uri

    @staticmethod
    def to_base64(
        src: InputLike, format: str = "png", split_to_pages: bool = False
    ) -> str:
        # Always return a single base64 image. PDFs are merged into one image upstream.
        data, _ = InputProcessor._read_any(src)
        try:
            # Use optimized image processing with VLM resizing
            image = InputProcessor.to_image(src, scale=1.5, max_dimension=2048)
        except Exception:
            # Fallback: try to decode directly
            image = Image.open(io.BytesIO(data))
            image = exif_transpose(image)
            image = image.convert("RGB")
            # Apply VLM resizing to fallback images too
            image = InputProcessor._resize_for_vlm(image, max_dimension=2048)

        buf = io.BytesIO()
        save_kwargs: dict[str, object] = {}
        if hasattr(image, "info") and "icc_profile" in image.info:
            save_kwargs["icc_profile"] = image.info["icc_profile"]
        if format.lower() in ["jpg", "jpeg"]:
            save_kwargs["quality"] = 95
            save_kwargs["optimize"] = True
            format = "JPEG"
        elif format.lower() == "png":
            save_kwargs["optimize"] = True
            format = "PNG"
        image.save(buf, format=format, **save_kwargs)
        buf.seek(0)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def to_html_tag(self, src: InputLike, description: str, format: str = "png") -> str:
        base64_data = self.to_base64(src, format)
        escaped_description = html.escape(description, quote=True)
        return f"""
        <div>
            <img alt="{escaped_description[:20]}" src="data:image/png;base64,{base64_data}" />
            <span class="description">{escaped_description}</span>
        </div>
        """
