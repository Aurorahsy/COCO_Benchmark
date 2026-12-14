"""Resolve a target without putting credentials into serializable run settings."""

from __future__ import annotations

import os
import warnings
from getpass import GetPassWarning, getpass
from pathlib import Path
from urllib.parse import urlsplit


def normalize_endpoint(server: str, *, exact: bool = False) -> str:
    value = server.strip()
    if not value:
        raise ValueError("server is required")
    if "://" not in value:
        value = "http://" + value
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        raise ValueError("invalid server URL or port") from None
    if url.scheme not in {"http", "https"} or not url.hostname or port == 0:
        raise ValueError("server must use http or https and a valid host")
    if url.username is not None or "?" in value or "#" in value or any(c.isspace() for c in value):
        raise ValueError("use a URL without credentials, query, fragment or whitespace")
    if exact:
        return value
    value = value.rstrip("/")
    for suffix in ("/v1/chat/completions", "/v1"):
        if url.path.rstrip("/").endswith(suffix):
            return value.removesuffix(suffix)
    return value


def resolve_api_key(
    *,
    env: str | None = None,
    file: Path | None = None,
    prompt: bool = False,
    disabled: bool = False,
) -> str | None:
    if disabled:
        return None
    if file is not None:
        value = file.read_text(encoding="utf-8")
    elif prompt:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", GetPassWarning)
                value = getpass("API key: ")
        except (GetPassWarning, EOFError):
            raise ValueError("no API key input available") from None
    else:
        value = os.getenv(env if env is not None else "OPENAI_API_KEY")
        if value is None and env is None:
            return None
    key = (value or "").strip()
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError("API key is missing or invalid, expected one nonempty token")
    return key
