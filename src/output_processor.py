import json
import re
from typing import Any, Iterable, Tuple


def parse_vlm_sections(content: str) -> tuple[str, dict[str, Any] | None]:
    """Parse a single VLM page response into (description_markdown, details_json).

    The function supports either <markdown>/<raw> tags or <description>/<details> tags.
    If tags are missing, it tries to extract the first JSON object and treats
    the preceding text as description.
    """

    def _safe_json_loads(s: str) -> dict[str, Any] | None:
        try:
            return json.loads(s)
        except Exception:
            start = s.find("{")
            if start == -1:
                return None
            end = s.rfind("}")
            if end == -1 or end <= start:
                return None
            try:
                return json.loads(s[start : end + 1])
            except Exception:
                return None

    def _extract(tag: str) -> str | None:
        m = re.search(rf"<{tag}>[\s\S]*?</{tag}>", content)
        if not m:
            return None
        inner = re.sub(rf"^<{tag}>|</{tag}>$", "", m.group(0), flags=re.DOTALL)
        return inner.strip()

    md = _extract("markdown") or _extract("description")
    raw = _extract("raw") or _extract("details")

    details_obj = _safe_json_loads(raw) if raw else None
    if not md and not details_obj:
        details_obj = _safe_json_loads(content)
        if details_obj:
            md = content[: content.find("{")].strip()
        else:
            md = content.strip()
    return (md or "", details_obj)
