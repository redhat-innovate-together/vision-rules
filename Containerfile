# podman build --platform=linux/amd64 -t vision-rules modules/vision-rules
# podman run --platform=linux/amd64 -p 8501:8501 --rm -it localhost/vision-rules:latest

FROM registry.redhat.io/ubi9/python-312:latest

USER 0
WORKDIR /app
COPY --chown=1001:0 src/ /app/src/
COPY --chown=1001:0 .streamlit/ /app/.streamlit/
COPY --chown=1001:0 app.py requirements.txt /app/
RUN chown -R 1001:0 ./
USER 1001

# Install the dependencies
RUN pip install -U pip && \
    pip install -r requirements.txt

# NOTE: Custom CA certificates are handled by OpenShift ConfigMap
# mounted at /etc/ssl/certs/ca-bundle.crt (see deployment.yaml)

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--browser.gatherUsageStats", "false"]
