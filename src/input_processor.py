"""Image processing utilities for the PDF flyers parser."""

import base64
import html
import io
from pathlib import Path
from typing import Optional
from io import BytesIO
from tqdm import tqdm

from PIL import Image
from PIL.ImageOps import exif_transpose
from docling_core.types.io import DocumentStream
import pypdfium2

from src import InputLike


PDF_MAGIC = b"%PDF-"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"


class InputProcessor:

    @staticmethod
    def _is_streamlit_upload(obj) -> bool:
        # duck-type: Streamlit UploadedFile has .name, .type, .size, .getvalue()
        return (
            hasattr(obj, "getvalue") and hasattr(obj, "name") and hasattr(obj, "size")
        )

    @staticmethod
    def _read_all(src: InputLike) -> tuple[bytes, Optional[str]]:

        if isinstance(src, Image.Image):
            # normalize orientation + mode, pick PNG if alpha else JPEG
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
            p = Path(s)
            return p.read_bytes(), p.name

        if InputProcessor._is_streamlit_upload(src):
            # safest: avoids messing with the internal buffer position
            return bytes(src.getvalue()), getattr(src, "name", "upload")

        # generic file-like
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
        if cur not in {"pdf", "png", "jpg", "jpeg"}:
            return f"{Path(name).stem}.{ext}"
        if ext == "jpg" and cur == "jpeg":
            return name
        if ext in {"pdf", "png", "jpg"} and cur not in {ext, "jpeg"}:
            return f"{Path(name).stem}.{ext}"
        return name

    @staticmethod
    def to_images(src: InputLike, scale: float = 2.0) -> list[Image.Image]:
        data, _ = InputProcessor._read_all(src)
        if data.startswith(PDF_MAGIC):
            pdf = pypdfium2.PdfDocument(data)
            return [
                page.render(scale=scale).to_pil().convert("RGB")
                for page in tqdm(pdf, desc="Rendering PDF pages", unit="page")
            ]
        else:
            return [Image.open(io.BytesIO(data)).convert("RGB")]

    @staticmethod
    def to_document_stream(
        src: InputLike,
        default_name_stem: str = "document",
        split_to_pages: bool = False,
    ) -> list[DocumentStream]:
        data, name_hint = InputProcessor._read_all(src)

        if split_to_pages:
            document_streams = []
            for i, img in enumerate(InputProcessor.to_images(src)):
                data, name_hint = InputProcessor._read_all(img)
                name = InputProcessor._ensure_name(name_hint, data, default_name_stem)
                document_streams.append(
                    DocumentStream(name=f"{name}-{i}", stream=BytesIO(data))
                )
            return document_streams
        else:
            return [DocumentStream(name=name_hint, stream=BytesIO(data))]

    @staticmethod
    def to_base64(
        src: InputLike, format: str = "png", split_to_pages: bool = False
    ) -> list[str]:

        data, _ = InputProcessor._read_all(src)
        if split_to_pages or data.startswith(PDF_MAGIC):
            # flatten the list of lists
            return [
                b64
                for img in InputProcessor.to_images(src, scale=2.0)
                for b64 in InputProcessor.to_base64(img, format, split_to_pages=False)
            ]
        else:
            # Handle PNG, JPEG, and other image formats
            try:
                image = Image.open(io.BytesIO(data))
                # Apply EXIF orientation if present
                image = exif_transpose(image)
                # Convert to RGB for consistent output
                image = image.convert("RGB")
            except Exception as e:
                raise ValueError(f"Failed to process image: {e}")

            # Encode to specified format
            buffer = io.BytesIO()

            # Preserve ICC profile if available and format supports it
            save_kwargs = {}
            if hasattr(image, "info") and "icc_profile" in image.info:
                save_kwargs["icc_profile"] = image.info["icc_profile"]

            # Format-specific options
            if format.lower() in ["jpg", "jpeg"]:
                save_kwargs["quality"] = 95
                save_kwargs["optimize"] = True
                format = "JPEG"  # PIL expects uppercase
            elif format.lower() == "png":
                save_kwargs["optimize"] = True
                format = "PNG"  # PIL expects uppercase

            image.save(buffer, format=format, **save_kwargs)
            buffer.seek(0)

            return [base64.b64encode(buffer.getvalue()).decode("utf-8")]

    def to_html_tag(self, src: InputLike, description: str, format: str = "png") -> str:
        base64_data = self.to_base64(src, format)
        escaped_description = html.escape(description, quote=True)
        return f"""
        <div>
            <img alt="{escaped_description[:20]}" src="data:image/png;base64,{base64_data}" />
            <span class="description">{escaped_description}</span>
        </div>
        """
