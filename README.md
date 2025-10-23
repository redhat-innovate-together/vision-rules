# Vision-Rules: AI-Powered Receipt Analyzer

Vision-Rules is an intelligent receipt processing application that combines multiple AI models to extract, analyze, and validate information from receipt images. Using LangGraph orchestration, it coordinates a Vision-Language Model (VLM) for text extraction with a separate reasoning model for intelligent analysis and rule-based validation.

The application demonstrates advanced AI orchestration patterns, multi-model coordination, and practical document processing workflows applicable to invoice processing, form extraction, document classification, and compliance checking.

## Key Features

- **Multi-Model AI Architecture**: Specialized VLM for vision tasks, reasoning model for analysis
- **LangGraph Workflow Engine**: Structured, observable processing pipeline
- **Configurable Segmentation**: Process large receipts by splitting into overlapping segments (0-2048px)
- **Interactive Chat**: Ask questions about processed documents in natural language
- **Multi-Provider Support**: Works with OpenAI, Gemini, Ollama, MLX, and custom endpoints
- **Czech Language Support**: Full multilingual capabilities with Czech language prompts
- **Session-Based History**: Context-aware conversations with persistent memory
- **Real-Time Streaming**: Live progress tracking with token usage metrics

## Architecture Overview

### Key Components

- `app.py`: Streamlit entrypoint. Loads environment, initializes config, session state, and page navigation.
- `src/core_app.py`: App initialization and environment-driven model config; caching and helpers for model discovery.
- `src/config.py`: Strongly-typed app configuration, session-backed; helpers to sync nested fields and validate configured models.
- `src/model_discovery.py`: Detects OpenAI-compatible endpoints and lists models; includes capability probes and YAML output.
- `src/input_processor.py`: File handling (PDF/images) to image segments; high-DPI PDF rendering and smart splitting.
- `src/graph.py`: LangGraph workflow (bootstrap → prepare_input → recognize loop → analyze → validate → chat loop) and async invoker.
- `src/core_processing.py`: Orchestrates document processing with callbacks and metrics.
- `src/core_chat.py`: Handles chat turns via LangGraph interrupt/resume with streaming updates and metrics.
- `src/core_session.py`: Session state keys, initialization, clearing, and per-session checkpointer.
- `src/prompts.py`: Loads YAML prompt templates, merges user overrides, renders templates with parameters and JSON schema.
- `src/page_chat.py`: Main UI page for upload, processing, results, and Q&A.
- `src/page_configuration.py`: Settings UI: discovery, provider/host/model selection, parameters, exclusions, debug and scan toggles.
- `src/page_prompts.py`: Prompts & language UI with validation and reset to defaults.
- `src/ui_model_selector.py`: Reusable model selection widget with manual and discovered modes, connection tests.
- `src/ui_components.py`: Shared UI parts: uploader, messages, metrics, new-thread button, error display.
- `src/ui_results.py`: Results tabs for validation, receipt content, segments, and debug; zip download helper.
- `src/st_cb.py`: Streamlit and metrics callback handlers for progress, token usage, and tool details.
- `src/db.py`: In-memory blob store for uploaded files and generated segments (mem:// URIs).
- `src/__init__.py`: Package metadata and global defaults.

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

## Local Deployment

### Prerequisites

- Python 3.12+
- UV package manager (recommended) or pip
- Access to AI model endpoints (OpenAI, Gemini, or local models)

### Installation

**Create virtual environment and install dependencies:**

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Configuration

Application can be configured through environment variables or `.env` file.

**Model Configuration**:

- `OPENAI_API_KEY` - OpenAI API token
- `GEMINI_API_KEY` - Google Gemini API token
- `MAAS_GEMINI_API_KEY` - Gemini API proxied by MaaS
- `LOCAL_MODEL_SCAN` - Enable scanning localhost and local network for AI models (disabled by default)

**Pre-configured Models** (optional):

- `VLM_PROVIDER` - VLM provider (openai, gemini, rhoai, ollama, mlx)
- `VLM_HOST` - VLM endpoint host
- `VLM_MODEL_ID` - VLM model identifier
- `VLM_API_KEY` - VLM authentication token
- `REASONING_PROVIDER` - Reasoning model provider
- `REASONING_HOST` - Reasoning model endpoint host
- `REASONING_MODEL_ID` - Reasoning model identifier
- `REASONING_API_KEY` - Reasoning model authentication token

**Processing Configuration**:

- `LLM_DEBUG` - Enable debug mode with detailed logging and streaming (disabled by default)
- `SEGMENT_SIZE` - Image segment size in pixels (0-2048, default: 512). Set to 0 to process original image without segmentation

**Observability** (optional):

- `LANGFUSE_HOST` - Langfuse host URL for tracing
- `LANGFUSE_PUBLIC_KEY` - Langfuse public key
- `LANGFUSE_SECRET_KEY` - Langfuse secret key

**SSL Customization** (for MaaS with custom CA):

- `REQUESTS_CA_BUNDLE` - Path to CA bundle
- `SSL_CERT_FILE` - Path to CA bundle

Use the [`setup_ssl.sh`](./setup_ssl.sh) script to configure custom CA certificates.

### Running Locally

```bash
uv run streamlit run app.py
```

The application will be available at `http://localhost:8501`.

### Model Discovery

The application automatically discovers available AI models from:

- **Cloud providers**: OpenAI and Gemini (requires API keys)
- **Local models**: Ollama and MLX servers running on localhost
- **Network models**: AI endpoints accessible on your network (when `LOCAL_MODEL_SCAN` is enabled)
- **Custom endpoints**: Any OpenAI-compatible API

1. Go to **Settings** page to select AI provider, host, and model
2. Configure model parameters (temperature, max tokens)
3. Models pre-configured via environment variables are marked as **🔒 Preconfigured**

### Basic Usage

1. **Configure Models**: Go to Settings page to select VLM and reasoning models
2. **Upload Document**: In the Chat page, upload a PDF or PNG file
3. **Process**: Click "Process file" to analyze the document
4. **Chat**: Ask questions about the processed document in natural language

## OpenShift Deployment

### Prerequisites

- Red Hat OpenShift Container Platform 4.15 or later
- Access to the OpenShift CLI (`oc`)
- Cluster admin role or project admin permissions
- Podman or Docker CLI for building container images
- Access to AI model endpoints (OpenShift AI, RHEL AI, or cloud providers)
- Container registry access (quay.io, OpenShift internal registry, etc.)

### Building the Container Image

1. Build the container image using Podman:

   ```bash
   podman build --platform=linux/amd64 -t vision-rules:latest .
   ```

2. Tag the image for your container registry:

   ```bash
   podman tag vision-rules:latest quay.io/<your-username>/vision-rules:latest
   ```

3. Push the image to the container registry:

   ```bash
   podman push quay.io/<your-username>/vision-rules:latest
   ```

   **Note**: Ensure the image is publicly accessible or configure OpenShift with pull secrets for your private registry.

### Deploying to OpenShift

The deployment consists of six YAML files:

1. **configmap.yaml** - Model configuration (provider, host, model ID)
2. **secrets.yaml** - API keys and authentication tokens
3. **ca-bundle-configmap.yaml** - Custom CA certificates (optional)
4. **deployment.yaml** - Application deployment (pods)
5. **service.yaml** - Internal cluster service
6. **route.yaml** - External HTTPS route

#### Step 1: Create Project

```bash
oc new-project vision-rules
```

#### Step 2: Configure Models with ConfigMap

Edit `configmap.yaml` to pre-configure VLM and Reasoning models:

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: vision-rules-config
  labels:
    app: vision-rules
data:
  # VLM (Vision Language Model) Configuration
  VLM_PROVIDER: "rhoai"
  VLM_HOST: "litellm-litemaas.genai.svc.cluster.local"
  VLM_MODEL_ID: "gemma3-27b"

  # Reasoning Model Configuration
  REASONING_PROVIDER: "rhoai"
  REASONING_HOST: "litellm-litemaas.genai.svc.cluster.local"
  REASONING_MODEL_ID: "gpt-oss"

  # Optional Settings
  LOCAL_MODEL_SCAN: "false"
  LLM_DEBUG: "false"
  SEGMENT_SIZE: "512"
```

Apply the ConfigMap:

```bash
oc apply -f configmap.yaml -n vision-rules
```

#### Step 3: Configure API Keys with Secrets

Create secrets for API keys if your models require authentication:

```bash
oc create secret generic vision-rules-secrets \
  --from-literal=vlm-api-key='your-vlm-token-here' \
  --from-literal=reasoning-api-key='your-reasoning-token-here' \
  -n vision-rules
```

For cloud providers, use `openai-api-key` and/or `gemini-api-key` instead.

#### Step 4: Configure Custom CA Certificates (Optional)

If your AI model endpoints use custom or self-signed certificates:

```bash
# Extract OpenShift's CA bundle
oc get configmap -n openshift-config-managed default-ingress-cert \
  -o jsonpath='{.data.ca-bundle\.crt}' > ca-bundle.crt

# Create ConfigMap
oc create configmap ca-bundle \
  --from-file=ca-bundle.crt=ca-bundle.crt \
  -n vision-rules
```

The deployment mounts this at `/etc/ssl/certs/ca-bundle.crt` with `REQUESTS_CA_BUNDLE` and `SSL_CERT_FILE` environment variables.

#### Step 5: Deploy the Application

1. Edit `deployment.yaml` to update the container image location:

   ```yaml
   containers:
     - name: vision-rules
       image: quay.io/<your-username>/vision-rules:latest
   ```

2. Apply all resources:

   ```bash
   oc apply -f deployment.yaml -n vision-rules
   oc apply -f service.yaml -n vision-rules
   oc apply -f route.yaml -n vision-rules
   ```

3. Get the application URL:

   ```bash
   oc get route vision-rules -n vision-rules -o jsonpath='{.spec.host}'
   ```

4. Access Vision-Rules in your browser using the route URL.

### Updating Configuration

**Update ConfigMap:**

```bash
oc edit configmap vision-rules-config -n vision-rules
oc rollout restart deployment/vision-rules -n vision-rules
```

**Quick updates with oc set env:**

```bash
# Update single variable
oc set env deployment/vision-rules VLM_MODEL_ID=new-model-id -n vision-rules

# Update multiple variables
oc set env deployment/vision-rules \
  VLM_PROVIDER=gemini \
  VLM_MODEL_ID=gemini-1.5-pro-vision \
  -n vision-rules

# List current variables
oc set env deployment/vision-rules --list -n vision-rules
```

### Troubleshooting

**Pod fails to start (ImagePullBackOff)**:

```bash
oc describe pod <pod-name> -n vision-rules
```

For private registries, create pull secret:

```bash
oc create secret docker-registry regcred \
  --docker-server=<your-registry> \
  --docker-username=<username> \
  --docker-password=<password> \
  -n vision-rules

oc secrets link default regcred --for=pull -n vision-rules
```

**Pod crashes with memory errors**:

Edit deployment.yaml to increase memory limits:

```yaml
resources:
  limits:
    memory: "4Gi"
```

**Cannot access route**:

```bash
oc get route vision-rules -n vision-rules
oc describe route vision-rules -n vision-rules
oc logs -f deployment/vision-rules -n vision-rules
```

## License

MIT
