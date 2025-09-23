# Receipts Parser

An application that parses receipts provided either as PDF or PNG files and gives checks the content
according to the rules defined in natural language.

## Project Structure

```
modules/vision-rules/
├── app.py                      # Main application entry point
├── requirements.txt            # Python dependencies
├── Containerfile               # Container configuration
├── setup_ssl.sh                # SSL setup script for MaaS
├── README.md                   # This file
├── modelcar-setup/             # Model container setup
│   ├── Containerfile           # Model container build file
│   ├── Containerfile.local     # Model container build file for already downloaded models
│   ├── download_model.py       # Model download utility
│   └── README.md               # Setup instructions
└── src/                        # Source code modules
    ├── __init__.py             # Package initialization and constants
    ├── graph.py                # LangGraph document processing workflow
    ├── input_processor.py      # Input processing utilities (PDF pages merged to one image)
    ├── model_discovery.py      # AI model discovery and configuration
    ├── prompts.py              # Language-specific prompts
    ├── prompts.yaml            # Default prompt templates
    ├── output_processor.py     # Helpers for parsing model outputs
    ├── db.py                   # Lightweight blob store for files
    ├── config.py               # App configuration
    ├── ui_chat.py              # Main chat interface
    ├── ui_configuration.py     # Settings and configuration UI
    └── ui_prompts.py           # Prompt editing UI
```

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

### 🤖 Multi-Model Support

- **Automatic Model Discovery**: Automatically discovers AI models from various providers
- **Multiple Providers**: OpenAI, Gemini, local models (Ollama, MLX), and more
- **Local Network Scanning**: Optional scanning of local network for AI models with UI toggle
- **Flexible Configuration**: Environment variables or UI-based configuration

### 📄 Document Processing

- **Single Strategy**: Vision-Language Model (VLM) recognition followed by LLM analysis
- **File Support**: PDF and PNG/JPEG/HEIF/HEIC image files (PDF pages are merged into one image)
- **LangGraph Workflow**: Structured processing pipeline with error handling and human review

### 💬 Chat Interface

- **Interactive Chat**: Ask questions about processed documents
- **Streaming Responses**: Real-time AI responses with progress indicators
- **Session Management**: Multiple conversation threads
- **Metrics Tracking**: Processing time and token usage statistics

### ⚙️ Advanced Configuration

- **Model Parameters**: Adjustable temperature and max tokens
- **Debug Mode**: Detailed logging and error information
- **Local Scan Toggle**: UI checkbox to enable/disable local model scanning
- **SSL Support**: Custom CA certificates for enterprise deployments

### How It Works

1. **Upload Document**: Support for PDF and image files (PDF pages are merged vertically)
2. **LangGraph Processing**:
   - VLM Recognition: a VLM reads text from the image of the receipt
   - LLM Analysis: a separate LLM analyzes the recognized content and returns findings
   - Human review loop (optional)
3. **Interactive Chat**: Ask questions about the processed document
4. **Results**: Get structured analysis with metrics and conversation history

## Architecture Overview

The application is built with a modular, event-driven architecture using LangGraph for document processing workflows.

### Key Components

- **`app.py`**: Main Streamlit application with navigation and session management
- **`graph.py`**: LangGraph workflow: VLM recognition -> LLM analysis
- **`model_discovery.py`**: Automatic discovery of AI models across multiple providers
- **`ui_chat.py`**: Main chat interface with file upload and conversation
- **`ui_configuration.py`**: Settings page for model selection and configuration
- **`input_processor.py`**: Input handling and file processing utilities (PDF page merge)
- **`st_cb.py`**: Streamlit callback handlers for progress tracking
- **`prompts.py`**: Language-specific prompts and templates

### Processing Pipeline

The application uses LangGraph to create a structured workflow:

1. **Extract Node**: Document conversion using selected strategy
2. **VLM Recognition Node**: Vision model processing (if applicable)
3. **Analyze Node**: AI-powered document analysis
4. **Auto Check Node**: Quality validation
5. **Human Review Node**: Optional human intervention
6. **Apply Feedback Node**: Final processing and output

## License

MIT
