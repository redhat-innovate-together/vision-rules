#!/usr/bin/env python3
"""
Model Discovery Tool
Checks various OpenAI-compatible endpoints for available models and outputs in YAML format.
"""

from collections import defaultdict
import os
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import yaml
from urllib.parse import urlparse
from typing import Optional


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "<unknown>")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "<unknown>")
MAAS_GEMINI_API_KEY = os.getenv("MAAS_GEMINI_API_KEY", "<unknown>")


# Known external endpoints to check (localhost will be auto-discovered)
KNOWN_AI_ENDPOINTS = [
    "https://gemma-test.apps.brno-hack1-pool-b96ls.aws.rh-ods.com",
    "https://api.openai.com",
    "https://generativelanguage.googleapis.com",
    "https://gemini--apicast-production.apps.int.stc.ai.prod.us-east-1.aws.paas.redhat.com",
]

EXCLUDE_MODELS = [
    "preview",
    "beta",
    "deprecated",
    "test",
    "embedding",
    "gemini-1.5",
    "gemini-2.0",
    "gemma-3-1",
    "gemma-3-4",
    "gemma-3n",
    "aqa",
    "veo",
    "learnlm",
    "imagen",
]


def guess_provider(url: str, port: Optional[int]) -> str:
    """Guess the provider based on URL and port."""
    if "openai.com" in url:
        return "openai"
    elif "googleapis.com" in url or "gemini--apicast-production" in url:
        return "gemini"
    elif "rh-ods.com" in url:
        return "rhoai"
    elif port == 10240:
        return "mlx-openai-server"
    elif port == 8000:
        return "mlx-omni-server"
    elif port == 11434:
        return "ollama"
    else:
        return "unknown"


def get_local_network_range() -> str:
    """Get the local network range (e.g., 192.168.1.0/24)."""
    try:
        # Get default gateway to determine network range
        result = subprocess.run(
            ["route", "-n", "get", "default"],
            capture_output=True,
            text=True,
            check=True,
        )

        for line in result.stdout.split("\n"):
            if "interface:" in line:
                interface = line.split(":")[1].strip()
                break

        # Get IP of interface
        result = subprocess.run(
            ["ifconfig", interface], capture_output=True, text=True, check=True
        )

        for line in result.stdout.split("\n"):
            if "inet " in line and "netmask" in line:
                ip = line.split()[1]
                # Assume /24 network
                network_base = ".".join(ip.split(".")[:-1]) + ".0/24"
                return network_base

    except Exception as e:
        print(f"# Could not determine network range: {e}")

    # Fallback to common ranges
    return "192.168.1.0/24"


def scan_port(ip: str, port: int) -> bool:
    """Check if a port is open on given IP."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1)
        result = sock.connect_ex((ip, port))
        sock.close()
        return result == 0
    except:
        return False


def discover_local_endpoints() -> list[str]:
    """Discover potential OpenAI-compatible endpoints on local network and localhost."""
    common_ports = [3000, 5000, 8000, 8001, 8080, 10240, 11434]
    endpoints = []

    # Get network range
    network_range = get_local_network_range()
    print(f"# Scanning network range: {network_range}")

    # Extract base network (assuming /24)
    network_base = network_range.split("/")[0].rsplit(".", 1)[0]

    # Scan localhost first, then network IPs
    ips_to_scan = ["localhost"] + [f"{network_base}.{i}" for i in range(1, 255)]

    print(f"# Scanning {len(ips_to_scan)} IPs for {len(common_ports)} common ports...")

    # Use ThreadPoolExecutor for faster scanning
    with ThreadPoolExecutor(max_workers=50) as executor:
        futures = {}

        for ip in ips_to_scan:
            for port in common_ports:
                future = executor.submit(scan_port, ip, port)
                futures[future] = (ip, port)

        for future in as_completed(futures):
            host, port = futures[future]
            if future.result():
                endpoint = f"http://{host}:{port}"
                endpoints.append(endpoint)
                print(f"# Found open port: {endpoint}")

    return endpoints


def check_models_endpoint(base_url: str) -> Optional[list[dict]]:

    provider = guess_provider(base_url, None)

    """Check if /v1/models endpoint is available and return models."""
    models_url = (
        f"{base_url.rstrip('/')}/v1beta/openai/models"
        if provider == "gemini"
        else f"{base_url.rstrip('/')}/v1/models"
    )

    try:
        # Handle different authentication methods
        if provider == "openai":
            headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
        elif provider == "gemini":
            headers = {
                "Authorization": f"Bearer {GEMINI_API_KEY if 'googleapis.com' in base_url else MAAS_GEMINI_API_KEY}"
            }
        else:
            headers = {}

        response = requests.get(models_url, timeout=5, headers=headers)
        if response.status_code == 200:
            data = response.json()
            if "data" in data:
                return data["data"]
            elif isinstance(data, list):
                return data
            else:
                return [data]
    except Exception as e:
        # Only print errors for known endpoints, not discovered ones
        if not any(x in base_url for x in ["192.168.", "10.", "172."]):
            print(f"# Error checking {models_url}: {e}")
        return None

    return None


def discover_models(
    verbose: bool = True, enable_local_scan: Optional[bool] = None
) -> dict[str, list[dict]]:
    """
    Discover available models from various endpoints.

    Args:
        verbose: Whether to print discovery progress (default: True)
        enable_local_scan: Whether to enable local network scanning. If None, uses LOCAL_MODEL_SCAN environment variable

    Returns:
        Dictionary of dictionaries organized by provider with keys sorted alphabetically.
        Structure: {
            "provider_name": [
                {
                    "host": "hostname:port",
                    "model_id": "model identifier",
                    "provider": "provider name",
                    "endpoint": "full endpoint URL"
                },
                ...
            ],
            ...
        }
    """

    if enable_local_scan:
        if verbose:
            source = (
                "UI setting"
                if enable_local_scan is not None
                else "LOCAL_MODEL_SCAN environment variable"
            )
            print(f"# Starting network discovery ({source} enabled)")
        discovered_endpoints = discover_local_endpoints()
    else:
        if verbose:
            source = (
                "UI setting" if enable_local_scan is not None else "default behavior"
            )
            print(f"# Skipping local network discovery ({source})")
        discovered_endpoints = []

    # Combine known and discovered endpoints
    endpoints = KNOWN_AI_ENDPOINTS + discovered_endpoints

    seen = set()
    unique_endpoints = []
    for endpoint in endpoints:
        if endpoint not in seen:
            seen.add(endpoint)
            unique_endpoints.append(endpoint)

    endpoints = unique_endpoints
    results = []

    if verbose:
        print("# Model Discovery Results")
        print("# Checking endpoints for available models...")
        print()

    for endpoint in endpoints:
        parsed = urlparse(endpoint)
        host = parsed.hostname or parsed.netloc.split(":")[0]
        port = parsed.port
        provider = guess_provider(endpoint, port)

        if verbose:
            print(f"# Checking {endpoint}...")
        models = check_models_endpoint(endpoint)

        if models:
            for model in models:
                model_id = model.get("id", model.get("model", "unknown"))

                result = {
                    "host": f"{host}:{port}" if port else host,
                    "model_id": model_id,
                    "provider": provider,
                    "endpoint": endpoint,
                }
                results.append(result)
        elif verbose:
            print(f"# No models found at {endpoint}")

    # Group by provider and sort
    by_provider = {}
    for result in results:
        provider = result["provider"]
        if provider not in by_provider:
            by_provider[provider] = []
        by_provider[provider].append(result)

    # Return sorted by provider name
    return dict(sorted(by_provider.items()))


def models_by_host(
    models: list[dict], provider: str, exclude: list[str] = EXCLUDE_MODELS
) -> list[dict]:

    filtered_models = [
        m
        for m in models[provider]
        if not any(term in m["model_id"].lower() for term in exclude)
    ]

    # Group models by host
    models_by_host = defaultdict(list)
    for model in filtered_models:
        models_by_host[model["host"]].append(model)

    # Convert back to regular dict
    models_by_host = dict(models_by_host)

    return models_by_host


def guess_api_key(provider: str, host: str) -> str:
    """Get API key for cloud providers."""
    if provider not in ["openai", "gemini"]:
        return "N/A"

    if provider == "gemini":
        value = (
            os.environ.get("GEMINI_API_KEY", "")
            if "google" in host
            else os.environ.get("MAAS_GEMINI_API_KEY", "")
        )
    else:
        value = os.environ.get(f"{provider.upper()}_API_KEY", "")

    return value


def get_base_url(provider: str, endpoint: str) -> str:
    """Get formatted base URL for provider."""
    if provider == "openai":
        return f"{endpoint}/v1"
    elif provider == "gemini":
        return f"{endpoint}/v1beta/openai"
    else:
        return f"{endpoint}/v1"


def print_models_yaml(results: dict[str, list[dict]]):
    """Print models in YAML format using PyYAML."""
    print()
    print("# Available Models:")

    # Create the final structure and print with PyYAML
    output = {"models": results}
    yaml_str = yaml.dump(output, default_flow_style=False, sort_keys=False)
    print(yaml_str.strip())

    if not results:
        print(" # No models discovered")


def main():
    """Main function - discover models and print results."""
    results = discover_models(verbose=True)
    print_models_yaml(results)


if __name__ == "__main__":
    main()
