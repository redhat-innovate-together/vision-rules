# Receipts Parser

An application that parses receipts provided either as PDF or PNG files and gives checks the content
according to the rules defined in natural language.

## Installation

1. **Install dependencies:**

   ```
   uv venv --python 3.12 --seed
   source .venv/bin/activate
   uv pip install -r requirements.txt
   ```

## Configuration

Application can be configured through following system variables:

**Models**:

- `OPENAI_API_KEY` - A token to access OpenAI API
- `GEMINI_API_KEY` - A token to access Gemini API
- `MAAS_GEMINI_API_KEY` - A token to access Gemini API proxied by MaaS
- `LOCAL_MODEL_SCAN` - If truthy (1, true, yes, on), enables scanning localhost and local network for AI models (disabled by default)

**Processing**:

- `LLM_DEBUG` - If truthy (1, true, yes, on), enables debug mode with detailed logging and streaming (disabled by default)
- `SEGMENT_SIZE` - Image segment size in pixels (0-2048, default: 512). Set to 0 to process original image without segmentation

**Observability**:

- `LANGFUSE_HOST` - Langfuse Host
- `LANGFUSE_PUBLIC_KEY` - Langfuse Public key for observability and tracing
- `LANGFUSE_SECRET_KEY` - Langfuse Secret key for observability and tracing

There are two additional variables to setup custom CA to access models running at MaaS.
They can be setup using [`setup_ssl.sh`](./setup_ssl.sh) script in this directory.

**SSL Customization**:

- REQUESTS_CA_BUNDLE - path to CA bundle
- SSL_CERT_FILE - path to CA bundle

You can either export these variables or make them available in `.env` files.

Tokens can also be set in application UI.

## Usage

```bash
uv run streamlit run app.py
```

1. **Configure Models**: Go to Settings page to select AI provider, host, and model
2. **Upload Document**: In the Chat page, upload a PDF or PNG file
3. **Process**: Click "Process file" to analyze the document
4. **Chat**: Ask questions about the processed document in natural language

The application will automatically discover available AI models from:

- Cloud providers (OpenAI, Gemini)
- Local models (Ollama, MLX servers)
- Network-accessible AI endpoints

## Features

## How It Works

1. **Upload Document**: Support for PDF and image files
2. **Configurable Segmentation**:
   - PDFs rendered at 288 DPI using PyMuPDF
   - Images can be split into overlapping segments (configurable size: 0, 128-2048px, default: 512px)
   - **segment_size=0**: Process original image without resizing or segmentation
   - **segment_size>0**: Resize so shorter side matches segment_size, split into overlapping segments (50px overlap)
   - Each segment processed independently for optimal VLM performance
3. **LangGraph Processing**:
   - **Bootstrap**: Initialize session with system prompts
   - **Prepare Input**: Split image into segments if needed
   - **Recognize**: VLM reads text from each segment (with position hints)
   - **Analyze**: Merge recognition results from all segments into coherent content
   - **Validate**: Reasoning LLM validates merged content against business rules
   - **Human Review**: Optional feedback loop
4. **Interactive Chat**: Ask questions about the processed document
5. **Results**: Get validation with metrics, conversation history, and segment previews

## Architecture Overview

The application is built with a modular, event-driven architecture using LangGraph for document processing workflows.

### Key Components

- **`app.py`**: Main Streamlit application with navigation and session management
- **`graph.py`**: LangGraph workflow: bootstrap → prepare_input → recognize (loop) → analyze → validate
- **`model_discovery.py`**: Automatic discovery of AI models across multiple providers
- **`ui_chat.py`**: Main chat interface with file upload, conversation, and segment display
- **`ui_configuration.py`**: Settings page for model selection and configuration
- **`input_processor.py`**: Image segmentation and PDF rendering using PyMuPDF (fitz)
- **`st_cb.py`**: Streamlit callback handlers with real-time progress tracking and timers
- **`prompts.py`**: Language-specific prompts and templates
- **`db.py`**: In-memory blob storage for image segments

### Processing Pipeline

The application uses LangGraph to create a structured workflow:

1. **Bootstrap Node**: Initialize session and conversation history with system prompts
2. **Prepare Input Node**: Split image into segments based on configured segment_size (or process original if segment_size=0)
3. **Recognize Node** (loops): VLM extracts text from each segment (or full image) with position hints
   - First segment: "This is the first segment. Text at bottom may be incomplete."
   - Middle segments: "This is segment X/Y. Text at edges may be incomplete."
   - Last segment: "This is the last segment. Text at top may be incomplete."
4. **Analyze Node**: Merge recognition results from all segments into coherent content
   - Removes duplicates at segment boundaries
   - Creates unified receipt description
5. **Validate Node**: Reasoning LLM validates merged content against business rules
6. **Ask User Node**: Optional human review and feedback
7. **Apply Feedback Node**: Final processing and output

## License

MIT
