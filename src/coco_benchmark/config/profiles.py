"""Local template metadata and endpoint-bound credentials in the OS vault."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from .connection import normalize_endpoint

KEY_DIR = Path(".private/keys")
TEMPLATE_DIR = Path(".private/templates")


def validate_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]{1,48}", name) or name == "__proto__":
        raise ValueError("名称限 1–48 个字母、汉字、数字、下划线或短横线")
    return name


def target_url(raw):
    if "api_url" in raw and "endpoint" in raw:
        raise ValueError("choose endpoint or api_url")
    value = raw.get("api_url", raw.get("endpoint"))
    if not isinstance(value, str) or "\\" in value:
        raise ValueError("请填写 API 地址")
    exact = "api_url" in raw
    return normalize_endpoint(value, exact=exact) + ("" if exact else "/v1/chat/completions")


def _backend():
    # Do not use a user-installed fallback that could write secrets to plain text.
    if sys.platform == "darwin":
        from keyring.backends.macOS import Keyring
    elif sys.platform == "win32":
        from keyring.backends.Windows import WinVaultKeyring as Keyring
    else:
        from keyring.backends.SecretService import Keyring
    return Keyring()


def _vault(action, uid, url, *args):
    service = "COCO_Benchmark/" + sha256(url.encode()).hexdigest()
    try:
        return getattr(_backend(), action)(service, uid, *args)
    except Exception:  # noqa: BLE001 - do not expose vendor errors or credentials
        raise ValueError("系统凭据库不可用或未授权，请检查 keyring 或改用临时密钥。") from None


def valid_key(value):
    if (
        not isinstance(value, str)
        or not value
        or not value.isascii()
        or not value.isprintable()
        or any(c.isspace() for c in value)
    ):
        raise ValueError("请填写有效的 API Key")
    return value


def _metadata(name):
    path = KEY_DIR / (validate_name(name) + ".json")
    if path.is_symlink() or not path.is_file():
        raise ValueError("找不到该密钥配置")
    return json.loads(path.read_text("utf-8"))


def credential_catalog():
    """Only expose the owner, key name and destination. Legacy entries use their name."""
    entries = {}
    for path in sorted(KEY_DIR.glob("*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            data = _metadata(path.stem)
            owner = validate_name(data.get("owner", path.stem))
            endpoint = target_url({"api_url": data["endpoint"]})
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
        entries[path.stem] = {"owner": owner, "endpoint": endpoint}
    return entries


def profiles():
    return {name: info["endpoint"] for name, info in credential_catalog().items()}


def profile_for_owner(owner, url):
    validate_name(owner)
    matches = [
        name
        for name, info in credential_catalog().items()
        if info["owner"] == owner and info["endpoint"] == url
    ]
    if not matches:
        raise ValueError("该属主在当前 API 地址没有已保存的密钥")
    if len(matches) > 1:
        raise ValueError("该属主有多个可用密钥，请使用 --key-profile 或 auth.profile 指定密钥名称")
    return matches[0]


def save_key(name, url, value, *, owner=None):
    owner = validate_name(name if owner is None else owner)
    path = KEY_DIR / (validate_name(name) + ".json")
    if path.exists():
        raise ValueError("密钥名称已存在，请使用新名称")
    path.parent.mkdir(parents=True, exist_ok=True)
    uid = uuid4().hex
    _vault("set_password", uid, url, valid_key(value))
    try:
        with path.open("x", encoding="utf-8") as file:
            json.dump({"endpoint": url, "uid": uid, "owner": owner}, file)
    except OSError:
        _vault("delete_password", uid, url)
        raise


def check_profile(name, url):
    info = _metadata(name)
    if info["endpoint"] != url:
        raise ValueError("密钥绑定的 API 地址与本次请求不一致，请重新选择密钥")
    return info["uid"]


def get_key(name, url):
    return valid_key(_vault("get_password", check_profile(name, url), url))


def remove_key(name):
    info = _metadata(name)
    _vault("delete_password", info["uid"], info["endpoint"])
    (KEY_DIR / (name + ".json")).unlink()
