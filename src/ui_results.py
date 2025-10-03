"""Results display components."""

import zipfile
from io import BytesIO

import streamlit as st

from src.input_processor import InputProcessor


def render_validation_results(
    result: dict,
    filename: str,
    debug_mode: bool = False,
) -> None:
    """
    Display validation results in tabs.

    Args:
        result: Result dictionary from graph processing
        filename: Original filename for downloads
        debug_mode: Whether to show debug tab
    """
    # Check if processing was successful
    if result.get("error"):
        st.error(f"Processing failed: {result['error']}")
        return

    st.success("Receipt validation complete!")

    # Display results in tabs
    if debug_mode:
        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "☑️ Validation",
                "🧾 Receipt Content",
                "🖼️ Image Segments",
                "🔍 Debug",
            ]
        )
    else:
        tab1, tab2, tab3 = st.tabs(
            [
                "☑️ Validation",
                "🧾 Receipt Content",
                "🖼️ Image Segments",
            ]
        )

    with tab1:
        _render_validation_tab(result.get("validation", ""))

    with tab2:
        _render_receipt_tab(result.get("receipt", ""), result.get("image_uris", []))

    with tab3:
        _render_segments_tab(
            result.get("image_uris", []), result.get("recognition", []), filename
        )

    if debug_mode:
        with tab4:
            _render_debug_tab(result)


def _render_validation_tab(validation: str) -> None:
    """Render validation tab content."""
    st.subheader("Receipt Validation")
    if validation:
        st.markdown(validation)
    else:
        st.warning("Validation not completed or unavailable")


def _render_receipt_tab(receipt: str, image_uris: list) -> None:
    """Render receipt content tab."""
    st.subheader("Merged Receipt Content")
    if receipt:
        st.markdown(receipt)

        # Show segment information
        if len(image_uris) > 1:
            st.info(f"ℹ️ Content merged from {len(image_uris)} image segments")
    else:
        st.warning("No text was extracted from the receipt")


def _render_segments_tab(image_uris: list, recognition: list, filename: str) -> None:
    """Render image segments tab."""
    st.subheader("Image Segments")

    if not image_uris:
        st.info("No image segments available")
        return

    st.write(f"**Total segments:** {len(image_uris)}")

    # Display each segment
    for i, uri in enumerate(image_uris):
        with st.expander(f"Segment {i+1}/{len(image_uris)}", expanded=(i == 0)):
            try:
                image_bytes = InputProcessor.uri_to_bytes(uri)

                # Display image
                st.image(image_bytes, caption=f"Segment {i+1}", width="stretch")

                # Download button
                st.download_button(
                    label=f"📥 Download Segment {i+1}",
                    data=image_bytes,
                    file_name=f"{filename.rsplit('.', 1)[0]}_segment_{i+1}.png",
                    mime="image/png",
                    key=f"download_segment_{i}",
                )

                # Show recognition result for this segment
                if i < len(recognition):
                    st.markdown("**Recognition result:**")
                    st.text_area(
                        "Text recognized from this segment",
                        recognition[i],
                        height=150,
                        key=f"recognition_{i}",
                        label_visibility="collapsed",
                    )
            except Exception as e:
                st.error(f"Could not load segment {i+1}: {e}")

    # Download all segments as zip
    if len(image_uris) > 1:
        _render_zip_download(image_uris, filename)


def _render_zip_download(image_uris: list, filename: str) -> None:
    """Render download all segments as ZIP button."""
    try:
        zip_buffer = BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            for i, uri in enumerate(image_uris):
                image_bytes = InputProcessor.uri_to_bytes(uri)
                zip_file.writestr(
                    f"{filename.rsplit('.', 1)[0]}_segment_{i+1}.png",
                    image_bytes,
                )

        st.download_button(
            label=f"📦 Download All {len(image_uris)} Segments (ZIP)",
            data=zip_buffer.getvalue(),
            file_name=f"{filename.rsplit('.', 1)[0]}_segments.zip",
            mime="application/zip",
            key="download_all_segments",
        )
    except Exception as e:
        st.error(f"Could not create zip file: {e}")


def _render_debug_tab(result: dict) -> None:
    """Render debug information tab."""
    st.subheader("Debug Information")

    # Show segment processing details
    st.markdown("**Segment Processing**")
    total_segments = result.get("total_segments", 0)
    current_segment = result.get("current_segment", 0)
    st.write(f"Total segments: {total_segments}")
    st.write(f"Processed segments: {current_segment}")

    # Show raw recognition results
    recognition = result.get("recognition", [])
    if recognition:
        st.markdown("**Raw Recognition Results (per segment)**")
        for i, text in enumerate(recognition):
            with st.expander(f"Segment {i+1} Recognition"):
                st.code(text, language="markdown")
