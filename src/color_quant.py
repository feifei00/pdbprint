"""Compatibility re-export shim for `.core.color_quant`."""

from .core.color_quant import (
    analyze_color_cost,
    apply_color_quantization,
    hex_to_rgb,
    quantize_tri_colors,
    rgb_to_hex,
    srgb_to_lab,
)

__all__ = [
    "analyze_color_cost",
    "apply_color_quantization",
    "hex_to_rgb",
    "quantize_tri_colors",
    "rgb_to_hex",
    "srgb_to_lab",
]
