# podman build --platform=linux/amd64 -t vision-rules modules/vision-rules
# podman run --platform=linux/amd64 -p 8501:8501 --rm -it localhost/vision-rules:latest

FROM quay.io/centos/centos:stream10

RUN --mount=type=cache,target=/var/cache/dnf,sharing=locked dnf install -y \
    python3-pip \
    tesseract tesseract-osd tesseract-langpack-ces tesseract-langpack-slk tesseract-langpack-eng

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install "uv==0.8.15"

# https://docs.astral.sh/uv/guides/integration/docker
COPY --chown=1001:0 . /app
WORKDIR /app
RUN uv venv --python 3.12 --seed
ENV UV_LINK_MODE=copy
ENV PATH="/app/.venv/bin:$PATH"
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install -r requirements.txt --torch-backend=cpu --compile-bytecode

# https://docling-project.github.io/docling/installation/
#RUN pip install --no-binary :all: tesserocr

RUN /bin/sh setup_ssl.sh

USER 1001

# Collecting usage statistics. To deactivate, set browser.gatherUsageStats to false.
# Could not determine network range: [Errno 2] No such file or directory: 'route'
CMD ["uv", "run", "streamlit", "run", "app.py"]
