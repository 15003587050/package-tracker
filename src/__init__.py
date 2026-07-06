"""快递追踪系统 - 实时包裹检测"""

__version__ = "0.1.0"
__author__ = "15003587050"
__description__ = "实时包裹检测和追踪系统"

from src.tracker import (
    PackageDetector,
    PackageOCR,
    PackageMatcher,
    PackageTracker,
    RealtimePackageTracker,
)

__all__ = [
    "PackageDetector",
    "PackageOCR",
    "PackageMatcher",
    "PackageTracker",
    "RealtimePackageTracker",
]
