"""Compatibility re-export shim for `.core.prefs`."""

from .core.prefs import (
    CONFIG_DIR,
    DEFAULT_PALETTES,
    DEFAULT_UI_PREFS,
    LEGACY_CONFIG_DIRS,
    LEGACY_PALETTE_FILE,
    PALETTE_FILE,
    PREFS_FILE,
    load_palettes,
    load_ui_prefs,
    save_palettes,
    save_ui_prefs,
)

__all__ = [
    "CONFIG_DIR",
    "DEFAULT_PALETTES",
    "DEFAULT_UI_PREFS",
    "LEGACY_CONFIG_DIRS",
    "LEGACY_PALETTE_FILE",
    "PALETTE_FILE",
    "PREFS_FILE",
    "load_palettes",
    "load_ui_prefs",
    "save_palettes",
    "save_ui_prefs",
]
