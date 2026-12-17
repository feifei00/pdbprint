"""ChimeraX bundle shim re-exporting core update check helpers."""

from .core.update_check import (
    CHECK_INTERVAL_SEC,
    DEFAULT_RELEASE_URL,
    DEFAULT_TOOLSHED_URL,
    HTTP_TIMEOUT_SEC,
    UPDATE_URL,
    fetch_latest_release,
    is_newer_version,
    parse_version,
    should_auto_check,
)

__all__ = [
    "CHECK_INTERVAL_SEC",
    "DEFAULT_RELEASE_URL",
    "DEFAULT_TOOLSHED_URL",
    "HTTP_TIMEOUT_SEC",
    "UPDATE_URL",
    "fetch_latest_release",
    "is_newer_version",
    "parse_version",
    "should_auto_check",
]
