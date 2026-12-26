"""FoveaWHT-UI v2: spectral UI vision backbone with foveal token routing."""
from .model import (
    CLASSES,
    UIv2Config,
    FoveaWHTUI,
    build_model,
    route_count,
)
from .stem import spectral_stem, wht_patches, triton_bf16_supported
from .decode import decode, scale_detections

__all__ = [
    "CLASSES",
    "UIv2Config",
    "FoveaWHTUI",
    "build_model",
    "route_count",
    "spectral_stem",
    "wht_patches",
    "triton_bf16_supported",
    "decode",
    "scale_detections",
]
