from abc import ABC, abstractmethod
from typing import Any
from PIL import Image
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    TesseractOcrOptions,
    VlmPipelineOptions,
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options_vlm_model import ApiVlmOptions
from docling.document_converter import (
    DocumentConverter,
    ImageFormatOption,
    PdfFormatOption,
)
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling_core.types.doc.base import ImageRefMode
from openai.types.chat.completion_create_params import ResponseFormat


from src import InputLike
from src.input_processor import InputProcessor
from src.prompts import get_prompt


class DocumentConverterInterface(ABC):
    """Abstract interface for document conversion services."""

    @abstractmethod
    def convert(self, source: InputLike) -> tuple[str, list[Image.Image]]:
        """Convert input source to markdown text and extracted images.

        Args:
            source: Input document (file path, bytes, PIL Image, etc.)

        Returns:
            Tuple of (markdown_text, list_of_images)
        """
        pass


class DoclingOcrService(DocumentConverterInterface):

    def __init__(
        self,
        *,
        images_scale: float = 2.0,
        split_to_pages: bool = False,
        image_mode: ImageRefMode = ImageRefMode.PLACEHOLDER,
        image_placeholder: str = "!!!image.png",
    ):
        pipeline_options = PdfPipelineOptions(
            images_scale=images_scale,
            generate_page_images=False,
            generate_picture_images=False,
            do_ocr=True,
            ocr_options=TesseractOcrOptions(),
        )

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                    pipeline_cls=StandardPdfPipeline,
                    backend=PyPdfiumDocumentBackend,
                ),
                InputFormat.IMAGE: ImageFormatOption(
                    pipeline_options=pipeline_options,
                    pipeline_cls=StandardPdfPipeline,
                    backend=PyPdfiumDocumentBackend,
                ),
            }
        )

        self.split_to_pages = split_to_pages
        self.image_mode = image_mode
        self.image_placeholder = image_placeholder

    def convert(self, source: InputLike) -> tuple[str, list[Image.Image]]:
        streams = InputProcessor.to_document_stream(
            source, split_to_pages=self.split_to_pages
        )
        results = self.converter.convert_all(streams)
        return (
            "\n\n".join(
                [
                    result.document.export_to_markdown(
                        image_mode=self.image_mode,
                        image_placeholder=self.image_placeholder,
                    )
                    for result in results
                ]
            ),
            [
                p.get_image(result.document)
                for result in results
                for p in result.document.pictures
            ],
        )


class DoclingVlmService(DocumentConverterInterface):

    def __init__(
        self,
        *,
        config: dict[str, Any],
        language: str = "cz",
        images_scale: float = 2.0,
        split_to_pages: bool = False,
        image_mode: ImageRefMode = ImageRefMode.PLACEHOLDER,
        image_placeholder: str = "!!!image.png",
    ):
        pipeline_options = VlmPipelineOptions(enable_remote_services=True)

        pipeline_options.vlm_options = ApiVlmOptions(
            url=f"{config['base_url']}/chat/completions",
            params=dict(model=config["model_name"], stream_usage=True, stream=True),
            headers={"Authorization": f"Bearer {config['api_key']}"},
            timeout=config["timeout"],
            prompt=get_prompt("docling->vlm", language),
            response_format=ResponseFormat.MARKDOWN,
        )

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                    pipeline_cls=VlmPipeline,
                ),
                InputFormat.IMAGE: ImageFormatOption(
                    pipeline_options=pipeline_options,
                    pipeline_cls=VlmPipeline,
                ),
            }
        )

        self.split_to_pages = split_to_pages
        self.image_mode = image_mode
        self.image_placeholder = image_placeholder

    def convert(self, source: InputLike) -> tuple[str, list[Image.Image]]:
        streams = InputProcessor.to_document_stream(
            source, split_to_pages=self.split_to_pages
        )
        results = self.converter.convert_all(streams)

        return (
            "\n\n".join(
                [
                    result.document.export_to_markdown(
                        image_mode=self.image_mode,
                        image_placeholder=self.image_placeholder,
                    )
                    for result in results
                ]
            ),
            [
                p.get_image(result.document)
                for result in results
                for p in result.document.pictures
            ],
        )
