"""Hash-keyed STT cache — re-running the same audio must not re-pay the STT vendor.

Key: `transcript:<sha256[:16] of audio>:<stt model id>` in `.transcribe_cache.json`
(cwd by default, `STT_CACHE_PATH` to override). The request parameters that change
what the vendor returns (keyterms, speaker count, language) are stored alongside the
text and compared on lookup: same audio + same model but a different request is a
miss, never a stale hit.

Cache failures are never fatal — a corrupt or unwritable cache file degrades to
"no cache", it does not lose a transcript.
"""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from meeting_transcribe.core.hashing import file_hash
from meeting_transcribe.core.pipeline_report import utc_timestamp

CACHE_FILENAME = ".transcribe_cache.json"


def cache_path() -> Path:
    """`STT_CACHE_PATH` if set, else `.transcribe_cache.json` in the working directory."""
    override = os.environ.get("STT_CACHE_PATH")
    return Path(override).expanduser() if override else Path.cwd() / CACHE_FILENAME


def cache_key(audio_path: str, stt_model: str) -> str:
    """Stable per-(audio content, model) key. Renaming or moving the file still hits."""
    return f"transcript:{file_hash(audio_path)}:{stt_model}"


def request_params(
    keyterms: list[str] | None,
    num_speakers: int,
    language_code: str | None,
    vocab_prompt: str | None = None,
) -> dict[str, Any]:
    """The inputs (besides audio + model) that change what STT returns."""
    return {
        "keyterms": sorted(keyterms or []),
        "num_speakers": num_speakers,
        "language_code": language_code,
        "vocab_prompt": vocab_prompt,
    }


def _params_id(params: dict[str, Any]) -> str:
    """Short stable id for one STT request shape, used to slot variants under a key."""
    canonical = json.dumps(params, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _load(path: Path) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def lookup(key: str, params: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Cached (text, meta) for this key + request, or None when there is no such variant."""
    entry = _load(cache_path()).get(key)
    if not isinstance(entry, dict):
        return None
    variants = entry.get("variants")
    if not isinstance(variants, dict):
        return None
    variant = variants.get(_params_id(params))
    if not isinstance(variant, dict) or not isinstance(variant.get("text"), str):
        return None
    if variant.get("params") != params:  # id collision or hand-edited file
        return None
    meta = variant.get("meta")
    return variant["text"], dict(meta) if isinstance(meta, dict) else {}


def store(key: str, text: str, meta: dict[str, Any], params: dict[str, Any], stt_model: str) -> None:
    """Write the transcript under `key`. Best effort — a failure here only costs a cache hit.

    Variants (different language / keyterms / speaker count for the same audio + model)
    live side by side, so alternating between them does not evict and re-pay.
    """
    path = cache_path()
    data = _load(path)
    entry = data.get(key)
    if not isinstance(entry, dict) or not isinstance(entry.get("variants"), dict):
        entry = {"stt_model": stt_model, "variants": {}}
    entry["variants"][_params_id(params)] = {
        "text": text,
        "meta": meta,
        "params": params,
        "cached_at": utc_timestamp(),
    }
    data[key] = entry
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".transcribe_cache.", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except OSError as e:
        print(f"  WARNING: could not write STT cache ({path}): {e}", file=sys.stderr)
