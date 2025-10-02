"""Process uploaded files (PDF, images) and convert to image segments."""

import base64
import io
from io import BytesIO
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
from PIL import Image
from PIL.ImageOps import exif_transpose
from pillow_heif import register_heif_opener  # type: ignore
from tqdm import tqdm

from src.db import from_uri as db_from_uri
from src.db import get_blob_store
from src.db import to_uri as db_to_uri

register_heif_opener()  # type: ignore

PDF_MAGIC = b"%PDF-"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
HEIF_BRANDS = (b"ftypheic", b"ftypheif", b"ftyphevc", b"ftypmif1", b"ftypmsf1")

_BLOB_STORE = get_blob_store()


class InputProcessor:
    """Process file uploads and convert to image segments."""

    @staticmethod
    def _is_streamlit_upload(obj) -> bool:
        """Check if object is a Streamlit UploadedFile."""
        return (
            hasattr(obj, "getvalue") and hasattr(obj, "name") and hasattr(obj, "size")
        )

    @staticmethod
    def _read_upload(uploaded_file) -> tuple[bytes, str]:
        """Read bytes from Streamlit uploaded file."""
        data = bytes(uploaded_file.getvalue())
        name = uploaded_file.name if hasattr(uploaded_file, "name") else "upload"
        return data, name

    @staticmethod
    def _infer_mime(data: bytes, filename: str) -> str:
        """Infer MIME type from file data and name."""
        # Try magic bytes first
        if data.startswith(PDF_MAGIC):
            return "application/pdf"
        if data.startswith(PNG_MAGIC):
            return "image/png"
        if data.startswith(JPEG_MAGIC):
            return "image/jpeg"
        if any(brand in data[:16] for brand in HEIF_BRANDS):
            return "image/heic"

        # Fallback to extension
        ext = Path(filename).suffix.lower().lstrip(".")
        mime_map = {
            "pdf": "application/pdf",
            "png": "image/png",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "heic": "image/heic",
            "heif": "image/heif",
        }
        return mime_map.get(ext, "application/octet-stream")

    # ---- Public API ----

    @staticmethod
    def persist_input(uploaded_file) -> str:
        """
        Store uploaded file in memory and return URI.

        Args:
            uploaded_file: Streamlit UploadedFile object

        Returns:
            Memory URI (mem://file/{id})
        """
        data, name = InputProcessor._read_upload(uploaded_file)
        mime = InputProcessor._infer_mime(data, name)
        fid = _BLOB_STORE.insert(data, name, mime)
        return db_to_uri(fid)

    @staticmethod
    def uri_to_bytes(uri: str) -> bytes:
        """Convert URI to raw bytes."""
        return _BLOB_STORE.get(db_from_uri(uri))[0]

    @staticmethod
    def uri_to_base64(uri: str) -> str:
        """Convert URI to base64 string for VLM."""
        return base64.b64encode(InputProcessor.uri_to_bytes(uri)).decode("utf-8")

    @staticmethod
    def _save_image_to_store(image: Image.Image, stem: str) -> str:
        """Save PIL Image to blob store and return URI."""
        im = exif_transpose(image).convert("RGB")
        buf = BytesIO()
        im.save(buf, format="PNG", optimize=True)
        buf.seek(0)
        name = f"{stem}.png"
        fid = _BLOB_STORE.insert(buf.getvalue(), name, "image/png")
        return db_to_uri(fid)

    @staticmethod
    def _resize_for_segments(
        image: Image.Image, target_size: int = 512
    ) -> Image.Image:
        """
        Resize image so shorter side is exactly target_size pixels.

        Args:
            image: PIL Image to resize
            target_size: Target size for shorter side (default: 512)

        Returns:
            Resized image with shorter side = target_size
        """
        width, height = image.size
        shorter_side = min(width, height)
        scale_factor = target_size / shorter_side
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        return image.resize((new_width, new_height), Image.Resampling.LANCZOS)

    @staticmethod
    def _split_image_to_segments(
        image: Image.Image, segment_size: int = 512, overlap: int = 50
    ) -> list[Image.Image]:
        """
        Split image into overlapping segments if needed.

        Args:
            image: PIL Image (should have shorter side = segment_size)
            segment_size: Size of each segment (default: 512)
            overlap: Overlap between segments in pixels (default: 50)

        Returns:
            List of image segments. If image fits in segment_size, returns [image]
        """
        width, height = image.size

        # No split needed if both dimensions fit
        if width <= segment_size and height <= segment_size:
            return [image]

        segments = []
        stride = segment_size - overlap

        if width > height:
            # Split horizontally (wide image)
            num_segments = (width - overlap + stride - 1) // stride
            for i in range(num_segments):
                left = i * stride
                right = min(left + segment_size, width)
                # Adjust left for last segment
                if right == width and right - left < segment_size:
                    left = max(0, width - segment_size)
                segment = image.crop((left, 0, right, height))
                segments.append(segment)
        else:
            # Split vertically (tall image)
            num_segments = (height - overlap + stride - 1) // stride
            for i in range(num_segments):
                top = i * stride
                bottom = min(top + segment_size, height)
                # Adjust top for last segment
                if bottom == height and bottom - top < segment_size:
                    top = max(0, height - segment_size)
                segment = image.crop((0, top, width, bottom))
                segments.append(segment)

        return segments

    @staticmethod
    def to_image_segments(
        src_uri: str,
        session_id: str,
        *,
        scale: float = 4.0,
        segment_size: int = 512,
        overlap: int = 50,
    ) -> list[str]:
        """
        Convert uploaded file to image segment URIs.

        Handles PDF (renders pages and merges) and images (PNG, JPEG, HEIC).
        If segment_size is 0, returns original image without resizing or segmentation.
        Otherwise, resizes so shorter side is segment_size, then splits if needed.

        Args:
            src_uri: Source file URI (mem://file/{id})
            session_id: Session ID for naming segments
            scale: PDF rendering scale - DPI = 72 * scale (default: 4.0 = 288 DPI)
            segment_size: Target size for segments (0 = no segmentation, default: 512)
            overlap: Overlap between segments (default: 50)

        Returns:
            List of segment URIs (mem://file/{id} for each segment)
        """
        # Read source data
        data = InputProcessor.uri_to_bytes(src_uri)

        # Handle PDF: render at high DPI then downsample for best quality
        # PyMuPDF (fitz) provides superior rendering quality compared to pypdfium2
        # Rendering at high DPI (e.g., 288 DPI with scale=4.0) and then
        # downsampling with LANCZOS produces much sharper results than
        # rendering at low DPI directly
        if data.startswith(PDF_MAGIC):
            doc = fitz.open(stream=data, filetype="pdf")
            pages: list[Image.Image] = []

            # Create transformation matrix for high-DPI rendering
            zoom_matrix = fitz.Matrix(scale, scale)

            for page in tqdm(doc, desc="Rendering PDF pages", unit="page"):
                # Render page to pixmap at high DPI
                pix = page.get_pixmap(matrix=zoom_matrix)
                # Convert to PIL Image
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                pages.append(img)

            doc.close()

            if not pages:
                raise ValueError("PDF has no renderable pages")

            # Merge pages vertically
            widths = [im.width for im in pages]
            heights = [im.height for im in pages]
            total_height = sum(heights)
            max_width = max(widths)

            merged = Image.new("RGB", (max_width, total_height), color=(255, 255, 255))
            y_offset = 0
            for im in pages:
                x_offset = (max_width - im.width) // 2
                merged.paste(im, (x_offset, y_offset))
                y_offset += im.height

            image = merged
        else:
            # Handle image file
            image = Image.open(io.BytesIO(data)).convert("RGB")

        # If segment_size is 0, skip resizing and segmentation
        if segment_size == 0:
            uri = InputProcessor._save_image_to_store(image, stem=f"full-{session_id}")
            return [uri]

        # Resize so shorter side is segment_size
        resized = InputProcessor._resize_for_segments(image, segment_size)

        # Split into segments
        segments = InputProcessor._split_image_to_segments(
            resized, segment_size, overlap
        )

        # Save each segment and return URIs
        segment_uris = []
        for i, segment in enumerate(segments):
            uri = InputProcessor._save_image_to_store(
                segment, stem=f"seg-{session_id}-{i}"
            )
            segment_uris.append(uri)

        return segment_uris
