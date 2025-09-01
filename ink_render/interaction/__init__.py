"""
Interaction module for 3D applications.

Provides camera systems, object picking, 3D manipulation,
and UI overlay functionality.
"""

from .camera import Camera, OrbitCamera, FPSCamera, OrthographicCamera
from .picker import (
    Ray, Picker, Sphere, Plane, BoundingBox, Triangle,
    IntersectionResult, IntersectionType, SkeletonPicker
)
from .manipulator import (
    Manipulator, ManipulatorType, ManipulatorAxis, ManipulatorHandle,
    ManipulatorState
)
from .ui import (
    UIManager, UIElement, UIButton, UILabel, UISlider, UICheckbox, UIPanel,
    UIRect, UIStyle, UIAlignment, UIState
)

__all__ = [
    # Camera system
    'Camera', 'OrbitCamera', 'FPSCamera', 'OrthographicCamera',
    
    # Picking system
    'Ray', 'Picker', 'Sphere', 'Plane', 'BoundingBox', 'Triangle',
    'IntersectionResult', 'IntersectionType', 'SkeletonPicker',
    
    # Manipulation system
    'Manipulator', 'ManipulatorType', 'ManipulatorAxis', 'ManipulatorHandle',
    'ManipulatorState',
    
    # UI system
    'UIManager', 'UIElement', 'UIButton', 'UILabel', 'UISlider', 'UICheckbox',
    'UIPanel', 'UIRect', 'UIStyle', 'UIAlignment', 'UIState'
]
