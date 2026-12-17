"""Zero-dependency non-blocking update check helpers for PDBPrint plugins."""

import json
import re
import time
import urllib.error
import urllib.request

UPDATE_URL = "https://pdbprint.com/version.json"
DEFAULT_RELEASE_URL = "https://github.com/feifei00/pdbprint/releases/latest"
DEFAULT_TOOLSHED_URL = "https://cxtoolshed.rbvi.ucsf.edu/apps/chimeraxpdbprint"
CHECK_INTERVAL_SEC = 86400
HTTP_TIMEOUT_SEC = 6.0
_MAX_RESPONSE_BYTES = 65536


def parse_version(ver_str):
    """Parse a semantic version string into an integer tuple."""
    text = str(ver_str or "").strip()
    if text.lower().startswith("v"):
        text = text[1:]
    parts = re.findall(r"\d+", text)
    if not parts:
        return (0,)
    return tuple(int(p) for p in parts)


def is_newer_version(remote_ver, current_ver):
    """Return True when remote_ver is strictly newer than current_ver."""
    r = parse_version(remote_ver)
    c = parse_version(current_ver)
    width = max(len(r), len(c))
    r_pad = r + (0,) * (width - len(r))
    c_pad = c + (0,) * (width - len(c))
    return r_pad > c_pad


def should_auto_check(prefs, now_ts=None):
    """Return True when auto-check is enabled and 24h have elapsed since last check."""
    if not isinstance(prefs, dict):
        return True
    if not bool(prefs.get("auto_check_updates", True)):
        return False
    now = float(time.time() if now_ts is None else now_ts)
    try:
        last_ts = float(prefs.get("last_update_check_ts", 0.0) or 0.0)
    except (TypeError, ValueError):
        last_ts = 0.0
    if last_ts > now + 3600.0:
        return True
    return (now - last_ts) >= CHECK_INTERVAL_SEC


def fetch_latest_release(
    host="chimerax",
    current_version="0.6.5",
    url=UPDATE_URL,
    timeout=HTTP_TIMEOUT_SEC,
    retries=3,
):
    """Fetch release metadata from static endpoint without sending telemetry.

    Retries transient TLS/network resets cleanly; returns None if still offline.
    """
    host_key = str(host or "chimerax").strip().lower()
    ua = f"PDBPrint-{host_key}/{current_version} (Mozilla/5.0)"
    attempts = max(1, int(retries))
    raw = None
    for _ in range(attempts):
        req = urllib.request.Request(
            str(url),
            headers={
                "User-Agent": ua,
                "Accept": "application/json",
                "Connection": "close",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
                raw = resp.read(_MAX_RESPONSE_BYTES + 1)
            break
        except Exception:
            raw = None
    if not raw or len(raw) > _MAX_RESPONSE_BYTES:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            return None

        sec = data.get(host_key)
        if not isinstance(sec, dict):
            sec = {}

        latest_ver = str(sec.get("version") or data.get("latest") or "").strip()
        if not latest_ver:
            return None

        default_url = DEFAULT_TOOLSHED_URL if host_key == "chimerax" else DEFAULT_RELEASE_URL
        page_url = str(sec.get("url") or default_url).strip() or default_url
        download_url = str(sec.get("download_url") or page_url or DEFAULT_RELEASE_URL).strip()
        fallback_url = str(sec.get("fallback_url") or DEFAULT_RELEASE_URL).strip()

        return {
            "has_update": is_newer_version(latest_ver, current_version),
            "latest_version": latest_ver,
            "current_version": str(current_version),
            "url": page_url,
            "download_url": download_url,
            "fallback_url": fallback_url,
            "notes_zh": str(data.get("notes_zh") or "").strip(),
            "notes_en": str(data.get("notes_en") or "").strip(),
        }
    except Exception:
        return None
