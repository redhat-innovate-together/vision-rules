#!/usr/bin/env python3
"""
Model Discovery Tool
Checks various OpenAI-compatible endpoints for available models and outputs in YAML format.
"""

import os
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional
from urllib.parse import urlparse

import requests
import yaml

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "<unknown>")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "<unknown>")
MAAS_GEMINI_API_KEY = os.getenv("MAAS_GEMINI_API_KEY", "<unknown>")

# Known external endpoints to check (localhost will be auto-discovered)
KNOWN_AI_ENDPOINTS = [
    "https://api.openai.com",
    "https://generativelanguage.googleapis.com",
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


# 32x32 transparent PNG as data URL for vision probing
TINY_PNG_DATA_URL: str = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0"
    "AAAAGklEQVR4nO3BAQEAAACCIP+vbkhAAQAAAO8GECAAARlDNO4AAAAASUVORK5CYII="
)


@dataclass(slots=True)
class DiscoveredModel:
    """A single discovered model entry.

    Attributes:
        host: Hostname with optional port where the model is served.
        model_id: Identifier of the model as reported by the endpoint.
        provider: Logical provider label (e.g., "openai", "gemini", "ollama").
    """

    host: str
    model_id: str
    provider: str
    openai_api_base_url: str


@dataclass(slots=True)
class DiscoveryResult:
    """Container for discovered models with query helpers."""

    models: list[DiscoveredModel] = field(default_factory=list)

    def by_provider(self, provider: str) -> list[DiscoveredModel]:
        """Return models belonging to a given provider."""
        provider_l = provider.lower()
        return [m for m in self.models if m.provider.lower() == provider_l]

    def by_host(self, host: str) -> list[DiscoveredModel]:
        """Return models served from a given host (host[:port])."""
        host_l = host.lower()
        return [m for m in self.models if m.host.lower() == host_l]

    def by_provider_and_host(self, provider: str, host: str) -> list[DiscoveredModel]:
        """Return models belonging to a given provider and host."""
        provider_l = provider.lower()
        host_l = host.lower()
        return [
            m
            for m in self.models
            if m.provider.lower() == provider_l and m.host.lower() == host_l
        ]

    def find_model(
        self, provider: str, host: str, model_id: str
    ) -> Optional[DiscoveredModel]:
        """Return a model by provider, host and model_id."""
        provider_l = provider.lower()
        host_l = host.lower()
        for m in self.models:
            if (
                m.provider.lower() == provider_l
                and m.host.lower() == host_l
                and m.model_id == model_id
            ):
                return m
        return None

    def providers(self) -> list[str]:
        """Return unique providers, sorted alphabetically."""
        return sorted({m.provider for m in self.models})

    def provider_hosts(self, provider: str) -> list[str]:
        """Return unique hosts for a given provider, sorted alphabetically."""
        hosts = {m.host for m in self.by_provider(provider)}
        return sorted(hosts)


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
    token = guess_api_key(provider, base_url)
    url = openai_api_base_url(provider, base_url)

    try:
        headers = {"Authorization": f"Bearer {token}"}

        response = requests.get(f"{url}/models", timeout=5, headers=headers)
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
        if not any(x in url for x in ["192.168.", "10.", "172."]):
            print(f"# Error checking '{url}': '{e}'")
        return None

    return None


def test_model_connection(
    host: str,
    model_id: str,
    api_key: str = "",
    capability: Optional[Literal["vlm", "reasoning"]] = None,
) -> tuple[bool, str]:
    """Test connection to model endpoint and verify model exists.

    Args:
        host: API host (e.g., "api.openai.com", "localhost:11434")
        model_id: Model identifier to verify
        api_key: Optional API key for authentication
        capability: Optional capability probe to run ("vlm" or "reasoning").

    Returns:
        Tuple of (success: bool, message: str)
    """
    if not host or not model_id:
        return False, "Please provide both Host and Model ID"

    # Build endpoint URL
    if not host.startswith(("http://", "https://")):
        # Try HTTPS first for external hosts, HTTP for localhost
        protocol = "http" if "localhost" in host or "127.0.0.1" in host else "https"
        base_url = f"{protocol}://{host}"
    else:
        base_url = host

    # Guess provider and construct OpenAPI base URL
    provider = guess_provider(base_url, None)

    # Use provided API key or guess from provider
    token = api_key if api_key else guess_api_key(provider, host)

    url = openai_api_base_url(provider, base_url)

    headers = {}
    if token and token != "N/A":
        headers["Authorization"] = f"Bearer {token}"

    try:
        response = requests.get(f"{url}/models", headers=headers, timeout=5)
        response.raise_for_status()

        data = response.json()

        # Extract models list
        if "data" in data:
            models = data["data"]
        elif isinstance(data, list):
            models = data
        else:
            models = [data]

        # Check if model_id exists in the list
        model_ids = [m.get("id", m.get("model")) for m in models if isinstance(m, dict)]

        if model_id in model_ids:
            # Optionally run capability probe
            if capability:
                cap = capability.lower().strip()
                supported, detail = _run_capability_probe(url, headers, model_id, cap)
                if supported:
                    return (
                        True,
                        f"✅ Model '{model_id}' found on {host} (capability: {cap} supported)",
                    )
                else:
                    detail_msg = f": {detail}" if detail else ""
                    return False, (
                        f"❌ Model '{model_id}' found but capability not supported: {cap}{detail_msg}"
                    )

            # No capability requested
            return True, f"✅ Model '{model_id}' found on {host}"
        else:
            available = ", ".join(model_ids[:5])
            if len(model_ids) > 5:
                available += f"... ({len(model_ids)} total)"
            return (
                False,
                f"❌ Model '{model_id}' not found. Available models: {available}",
            )

    except requests.exceptions.Timeout:
        return False, f"❌ Connection timeout to {host}"
    except requests.exceptions.ConnectionError:
        return False, f"❌ Cannot connect to {host}. Check host address and network."
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 401:
            return False, "❌ Authentication failed. Check your API key."
        elif e.response.status_code == 404:
            return False, f"❌ Endpoint not found at {url}. Verify the host address."
        else:
            return False, f"❌ HTTP error {e.response.status_code}: {e.response.reason}"
    except Exception as e:
        return False, f"❌ Error: {str(e)}"


def _build_vlm_probe_payload(model_id: str) -> dict[str, Any]:
    """Build a minimal chat completion payload that includes an image_url.

    Uses a static tiny transparent PNG data URL to avoid external dependencies.
    """
    return {
        "model": model_id,
        "max_tokens": 1,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "ping"},
                    {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URL}},
                ],
            }
        ],
    }


def _build_reasoning_probe_payload(model_id: str) -> dict[str, Any]:
    """Build a minimal chat completion payload that includes reasoning parameters."""
    return {
        "model": model_id,
        "max_tokens": 1,
        "reasoning": {"effort": "medium"},
        "messages": [
            {"role": "user", "content": "ping"},
        ],
    }


def _run_capability_probe(
    base_url: str, headers: dict[str, str], model_id: str, capability: str
) -> tuple[bool, Optional[str]]:
    """Attempt a provider-agnostic capability probe.

    Returns (supported, error_detail).
    """
    post_headers = {**headers, "Content-Type": "application/json"}
    if capability == "vlm":
        payload = _build_vlm_probe_payload(model_id)
    elif capability == "reasoning":
        payload = _build_reasoning_probe_payload(model_id)
    else:
        return True, None

    try:
        r = requests.post(
            f"{base_url}/chat/completions",
            json=payload,
            headers=post_headers,
            timeout=8,
        )
        if 200 <= r.status_code < 300:
            return True, None
        try:
            err = r.json()
            return False, str(err)
        except Exception:
            return False, r.text[:200]
    except Exception as e:
        return False, str(e)


def discover_models(
    verbose: bool = True, enable_local_scan: Optional[bool] = None
) -> DiscoveryResult:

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

                results.append(
                    DiscoveredModel(
                        host=f"{host}:{port}" if port else host,
                        model_id=model_id,
                        provider=provider,
                        openai_api_base_url=openai_api_base_url(provider, endpoint),
                    )
                )
        elif verbose:
            print(f"# No models found at {endpoint}")

    # Keep flat list; grouping provided by helper methods
    return DiscoveryResult(models=results)


def guess_api_key(provider: str, host: str) -> str:
    """Get API key for cloud providers."""
    if provider not in ["openai", "gemini"]:
        return "N/A"

    if provider == "gemini":
        value = GEMINI_API_KEY if "google" in host else MAAS_GEMINI_API_KEY
    else:
        value = os.environ.get(f"{provider.upper()}_API_KEY", "")

    return value


def openai_api_base_url(provider: str, endpoint: str) -> str:
    """Get formatted base URL for provider."""
    if provider == "gemini":
        return f"{endpoint}/v1beta/openai"
    # Add "/v1" only if not already present at the end of the endpoint
    if endpoint.rstrip("/").endswith("/v1"):
        return endpoint
    return f"{endpoint.rstrip('/')}/v1"


def print_models_yaml(results: DiscoveryResult):
    """Print models in YAML format using PyYAML."""
    print()
    print("# Available Models:")
    if not results.models:
        print(" # No models discovered")
        return

    # Group models by provider
    output: dict[str, list[dict]] = {}
    for provider in results.providers():
        models = results.by_provider(provider)
        output[provider] = [asdict(model) for model in models]

    yaml_str = yaml.dump({"models": output}, default_flow_style=False, sort_keys=False)
    print(yaml_str.strip())


def main():
    """Main function - discover models and print results."""
    results = discover_models(verbose=True)
    print_models_yaml(results)


if __name__ == "__main__":
    main()
