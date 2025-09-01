"""
Ink Render - Modular 3D skeleton animation system.

A comprehensive framework for skeleton animation, rendering, and interaction
built with modern game development practices.
"""

from . import math
from . import skeleton
from . import graphics
from . import interaction
from .renderer import SkeletonRenderer

__version__ = "0.1.0"
__author__ = "Ink Render Team"

__all__ = [
    'math',
    'skeleton', 
    'graphics',
    'interaction',
    'SkeletonRenderer'
]
