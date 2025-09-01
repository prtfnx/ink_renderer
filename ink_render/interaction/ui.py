"""
UI overlay system for 3D applications.

Provides immediate mode GUI elements, HUD display, and overlay
rendering for skeleton animation interface.
"""

import numpy as np
from typing import Optional, List, Dict, Any, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
import time

from ..math import vec3_length, vec3_subtract


class UIAlignment(Enum):
    """UI element alignment options."""
    TOP_LEFT = "top_left"
    TOP_RIGHT = "top_right"
    TOP_CENTER = "top_center"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM_RIGHT = "bottom_right"
    BOTTOM_CENTER = "bottom_center"
    CENTER_LEFT = "center_left"
    CENTER_RIGHT = "center_right"
    CENTER = "center"


class UIState(Enum):
    """UI element states."""
    NORMAL = "normal"
    HOVERED = "hovered"
    PRESSED = "pressed"
    DISABLED = "disabled"


@dataclass
class UIRect:
    """UI rectangle definition."""
    x: float
    y: float
    width: float
    height: float
    
    def contains_point(self, px: float, py: float) -> bool:
        """Check if point is inside rectangle."""
        return (self.x <= px <= self.x + self.width and 
                self.y <= py <= self.y + self.height)
    
    def center(self) -> Tuple[float, float]:
        """Get rectangle center point."""
        return (self.x + self.width * 0.5, self.y + self.height * 0.5)


@dataclass
class UIStyle:
    """UI element styling."""
    background_color: np.ndarray = field(default_factory=lambda: np.array([0.2, 0.2, 0.2, 0.8]))
    border_color: np.ndarray = field(default_factory=lambda: np.array([0.4, 0.4, 0.4, 1.0]))
    text_color: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0, 1.0]))
    hover_color: np.ndarray = field(default_factory=lambda: np.array([0.3, 0.3, 0.3, 0.8]))
    pressed_color: np.ndarray = field(default_factory=lambda: np.array([0.1, 0.1, 0.1, 0.8]))
    disabled_color: np.ndarray = field(default_factory=lambda: np.array([0.1, 0.1, 0.1, 0.5]))
    
    border_width: float = 1.0
    padding: float = 8.0
    font_size: float = 14.0
    corner_radius: float = 4.0


@dataclass
class UIElement:
    """Base UI element."""
    id: str
    rect: UIRect
    style: UIStyle = field(default_factory=UIStyle)
    visible: bool = True
    enabled: bool = True
    state: UIState = UIState.NORMAL
    tooltip: str = ""
    
    def update_state(self, mouse_x: float, mouse_y: float, mouse_pressed: bool) -> UIState:
        """Update element state based on mouse input."""
        if not self.enabled:
            self.state = UIState.DISABLED
            return self.state
        
        if self.rect.contains_point(mouse_x, mouse_y):
            if mouse_pressed:
                self.state = UIState.PRESSED
            else:
                self.state = UIState.HOVERED
        else:
            self.state = UIState.NORMAL
        
        return self.state


@dataclass
class UIButton(UIElement):
    """UI button element."""
    text: str = ""
    callback: Optional[Callable[[], None]] = None
    
    def click(self):
        """Handle button click."""
        if self.enabled and self.callback:
            self.callback()


@dataclass
class UILabel(UIElement):
    """UI label element."""
    text: str = ""
    alignment: UIAlignment = UIAlignment.CENTER_LEFT


@dataclass
class UISlider(UIElement):
    """UI slider element."""
    value: float = 0.0
    min_value: float = 0.0
    max_value: float = 1.0
    step: float = 0.01
    callback: Optional[Callable[[float], None]] = None
    
    def set_value(self, value: float):
        """Set slider value."""
        self.value = max(self.min_value, min(self.max_value, value))
        if self.callback:
            self.callback(self.value)
    
    def get_normalized_value(self) -> float:
        """Get value normalized to 0-1 range."""
        if self.max_value == self.min_value:
            return 0.0
        return (self.value - self.min_value) / (self.max_value - self.min_value)


@dataclass
class UICheckbox(UIElement):
    """UI checkbox element."""
    checked: bool = False
    text: str = ""
    callback: Optional[Callable[[bool], None]] = None
    
    def toggle(self):
        """Toggle checkbox state."""
        if self.enabled:
            self.checked = not self.checked
            if self.callback:
                self.callback(self.checked)


@dataclass
class UIPanel(UIElement):
    """UI panel container."""
    title: str = ""
    children: List[UIElement] = field(default_factory=list)
    collapsible: bool = False
    collapsed: bool = False
    
    def add_child(self, child: UIElement):
        """Add child element."""
        self.children.append(child)
    
    def remove_child(self, child: UIElement):
        """Remove child element."""
        if child in self.children:
            self.children.remove(child)


class UIManager:
    """
    Immediate mode UI manager.
    
    Manages UI elements, input handling, and rendering for overlay interface.
    """
    
    def __init__(self, window_width: int, window_height: int):
        """
        Initialize UI manager.
        
        Args:
            window_width: Window width in pixels
            window_height: Window height in pixels
        """
        self.window_width = window_width
        self.window_height = window_height
        
        # UI state
        self.elements: Dict[str, UIElement] = {}
        self.panels: List[UIPanel] = []
        self.render_queue: List[UIElement] = []
        
        # Input state
        self.mouse_x = 0.0
        self.mouse_y = 0.0
        self.mouse_pressed = False
        self.mouse_clicked = False
        self.hovered_element: Optional[UIElement] = None
        self.active_element: Optional[UIElement] = None
        
        # Styles
        self.default_style = UIStyle()
        self.dark_style = UIStyle(
            background_color=np.array([0.15, 0.15, 0.15, 0.9]),
            border_color=np.array([0.3, 0.3, 0.3, 1.0]),
            text_color=np.array([0.9, 0.9, 0.9, 1.0]),
            hover_color=np.array([0.25, 0.25, 0.25, 0.9]),
            pressed_color=np.array([0.1, 0.1, 0.1, 0.9])
        )
        
        # Performance info
        self.show_performance = False
        self.frame_time = 0.0
        self.fps = 0.0
        self.last_frame_time = time.time()
    
    def update_window_size(self, width: int, height: int):
        """Update window dimensions."""
        self.window_width = width
        self.window_height = height
    
    def update_mouse(self, x: float, y: float, pressed: bool, clicked: bool):
        """
        Update mouse input state.
        
        Args:
            x: Mouse X coordinate
            y: Mouse Y coordinate  
            pressed: Mouse button pressed state
            clicked: Mouse button clicked this frame
        """
        self.mouse_x = x
        self.mouse_y = y
        self.mouse_pressed = pressed
        self.mouse_clicked = clicked
    
    def begin_frame(self):
        """Begin UI frame - call at start of each frame."""
        # Update frame timing
        current_time = time.time()
        self.frame_time = current_time - self.last_frame_time
        self.fps = 1.0 / max(self.frame_time, 0.001)
        self.last_frame_time = current_time
        
        # Clear render queue
        self.render_queue.clear()
        
        # Update element states
        self.hovered_element = None
        for element in self.elements.values():
            if element.visible:
                old_state = element.state
                element.update_state(self.mouse_x, self.mouse_y, self.mouse_pressed)
                
                if element.state == UIState.HOVERED:
                    self.hovered_element = element
                
                # Handle clicks
                if (self.mouse_clicked and element.state == UIState.PRESSED and 
                    old_state == UIState.HOVERED):
                    self._handle_element_click(element)
    
    def end_frame(self):
        """End UI frame - call at end of each frame."""
        # Add performance overlay if enabled
        if self.show_performance:
            self._add_performance_overlay()
        
        # Sort render queue by layer/depth if needed
        # For now, render in order added
        pass
    
    def _handle_element_click(self, element: UIElement):
        """Handle element click."""
        if isinstance(element, UIButton):
            element.click()
        elif isinstance(element, UICheckbox):
            element.toggle()
        elif isinstance(element, UISlider):
            # Calculate new slider value based on mouse position
            local_x = self.mouse_x - element.rect.x
            normalized = local_x / element.rect.width
            new_value = element.min_value + normalized * (element.max_value - element.min_value)
            element.set_value(new_value)
    
    def button(self, id: str, text: str, x: float, y: float, width: float, height: float,
               callback: Optional[Callable[[], None]] = None, style: Optional[UIStyle] = None) -> bool:
        """
        Create/update button.
        
        Args:
            id: Unique button ID
            text: Button text
            x, y: Button position
            width, height: Button size
            callback: Click callback
            style: Button style
            
        Returns:
            True if button was clicked this frame
        """
        rect = UIRect(x, y, width, height)
        
        if id in self.elements:
            button = self.elements[id]
            if isinstance(button, UIButton):
                button.rect = rect
                button.text = text
                button.callback = callback
                if style:
                    button.style = style
            else:
                # Replace with button
                button = UIButton(id=id, rect=rect, text=text, callback=callback,
                                style=style or self.default_style)
                self.elements[id] = button
        else:
            button = UIButton(id=id, rect=rect, text=text, callback=callback,
                            style=style or self.default_style)
            self.elements[id] = button
        
        self.render_queue.append(button)
        return button.state == UIState.PRESSED and self.mouse_clicked
    
    def label(self, id: str, text: str, x: float, y: float, width: float, height: float,
              alignment: UIAlignment = UIAlignment.CENTER_LEFT, style: Optional[UIStyle] = None):
        """
        Create/update label.
        
        Args:
            id: Unique label ID
            text: Label text
            x, y: Label position
            width, height: Label size
            alignment: Text alignment
            style: Label style
        """
        rect = UIRect(x, y, width, height)
        
        if id in self.elements:
            label = self.elements[id]
            if isinstance(label, UILabel):
                label.rect = rect
                label.text = text
                label.alignment = alignment
                if style:
                    label.style = style
            else:
                label = UILabel(id=id, rect=rect, text=text, alignment=alignment,
                              style=style or self.default_style)
                self.elements[id] = label
        else:
            label = UILabel(id=id, rect=rect, text=text, alignment=alignment,
                          style=style or self.default_style)
            self.elements[id] = label
        
        self.render_queue.append(label)
    
    def slider(self, id: str, value: float, min_value: float, max_value: float,
               x: float, y: float, width: float, height: float,
               callback: Optional[Callable[[float], None]] = None, 
               style: Optional[UIStyle] = None) -> float:
        """
        Create/update slider.
        
        Args:
            id: Unique slider ID
            value: Current value
            min_value: Minimum value
            max_value: Maximum value
            x, y: Slider position
            width, height: Slider size
            callback: Value change callback
            style: Slider style
            
        Returns:
            Current slider value
        """
        rect = UIRect(x, y, width, height)
        
        if id in self.elements:
            slider = self.elements[id]
            if isinstance(slider, UISlider):
                slider.rect = rect
                slider.value = value
                slider.min_value = min_value
                slider.max_value = max_value
                slider.callback = callback
                if style:
                    slider.style = style
            else:
                slider = UISlider(id=id, rect=rect, value=value, min_value=min_value,
                                max_value=max_value, callback=callback,
                                style=style or self.default_style)
                self.elements[id] = slider
        else:
            slider = UISlider(id=id, rect=rect, value=value, min_value=min_value,
                            max_value=max_value, callback=callback,
                            style=style or self.default_style)
            self.elements[id] = slider
        
        self.render_queue.append(slider)
        return slider.value
    
    def checkbox(self, id: str, checked: bool, text: str, x: float, y: float,
                 width: float, height: float, callback: Optional[Callable[[bool], None]] = None,
                 style: Optional[UIStyle] = None) -> bool:
        """
        Create/update checkbox.
        
        Args:
            id: Unique checkbox ID
            checked: Current checked state
            text: Checkbox text
            x, y: Checkbox position
            width, height: Checkbox size
            callback: State change callback
            style: Checkbox style
            
        Returns:
            Current checked state
        """
        rect = UIRect(x, y, width, height)
        
        if id in self.elements:
            checkbox = self.elements[id]
            if isinstance(checkbox, UICheckbox):
                checkbox.rect = rect
                checkbox.checked = checked
                checkbox.text = text
                checkbox.callback = callback
                if style:
                    checkbox.style = style
            else:
                checkbox = UICheckbox(id=id, rect=rect, checked=checked, text=text,
                                    callback=callback, style=style or self.default_style)
                self.elements[id] = checkbox
        else:
            checkbox = UICheckbox(id=id, rect=rect, checked=checked, text=text,
                                callback=callback, style=style or self.default_style)
            self.elements[id] = checkbox
        
        self.render_queue.append(checkbox)
        return checkbox.checked
    
    def begin_panel(self, id: str, title: str, x: float, y: float, width: float, height: float,
                    collapsible: bool = True, style: Optional[UIStyle] = None) -> bool:
        """
        Begin panel container.
        
        Args:
            id: Unique panel ID
            title: Panel title
            x, y: Panel position
            width, height: Panel size
            collapsible: Whether panel can be collapsed
            style: Panel style
            
        Returns:
            True if panel is expanded and should render contents
        """
        rect = UIRect(x, y, width, height)
        
        if id in self.elements:
            panel = self.elements[id]
            if isinstance(panel, UIPanel):
                panel.rect = rect
                panel.title = title
                panel.collapsible = collapsible
                if style:
                    panel.style = style
            else:
                panel = UIPanel(id=id, rect=rect, title=title, collapsible=collapsible,
                              style=style or self.default_style)
                self.elements[id] = panel
        else:
            panel = UIPanel(id=id, rect=rect, title=title, collapsible=collapsible,
                          style=style or self.default_style)
            self.elements[id] = panel
        
        self.render_queue.append(panel)
        return not panel.collapsed
    
    def end_panel(self):
        """End panel container."""
        # Panel ending handled in begin_panel for immediate mode
        pass
    
    def _add_performance_overlay(self):
        """Add performance information overlay."""
        overlay_width = 200.0
        overlay_height = 80.0
        x = self.window_width - overlay_width - 10
        y = 10
        
        # Background panel
        self.begin_panel("performance_panel", "Performance", x, y, overlay_width, overlay_height,
                        collapsible=False, style=self.dark_style)
        
        # FPS label
        self.label("fps_label", f"FPS: {self.fps:.1f}", x + 10, y + 25, 180, 20,
                  style=self.dark_style)
        
        # Frame time label
        self.label("frame_time_label", f"Frame: {self.frame_time * 1000:.1f}ms", 
                  x + 10, y + 45, 180, 20, style=self.dark_style)
        
        self.end_panel()
    
    def get_render_data(self) -> List[Dict[str, Any]]:
        """
        Get render data for all UI elements.
        
        Returns:
            List of render data dictionaries
        """
        render_data = []
        
        for element in self.render_queue:
            if not element.visible:
                continue
            
            # Get appropriate color based on state
            if element.state == UIState.DISABLED:
                bg_color = element.style.disabled_color
            elif element.state == UIState.PRESSED:
                bg_color = element.style.pressed_color
            elif element.state == UIState.HOVERED:
                bg_color = element.style.hover_color
            else:
                bg_color = element.style.background_color
            
            data = {
                'type': type(element).__name__,
                'id': element.id,
                'rect': {
                    'x': element.rect.x,
                    'y': element.rect.y,
                    'width': element.rect.width,
                    'height': element.rect.height
                },
                'style': {
                    'background_color': bg_color,
                    'border_color': element.style.border_color,
                    'text_color': element.style.text_color,
                    'border_width': element.style.border_width,
                    'padding': element.style.padding,
                    'font_size': element.style.font_size,
                    'corner_radius': element.style.corner_radius
                },
                'state': element.state.value,
                'tooltip': element.tooltip
            }
            
            # Add element-specific data
            if isinstance(element, UIButton):
                data['text'] = element.text
            elif isinstance(element, UILabel):
                data['text'] = element.text
                data['alignment'] = element.alignment.value
            elif isinstance(element, UISlider):
                data['value'] = element.value
                data['normalized_value'] = element.get_normalized_value()
            elif isinstance(element, UICheckbox):
                data['checked'] = element.checked
                data['text'] = element.text
            elif isinstance(element, UIPanel):
                data['title'] = element.title
                data['collapsible'] = element.collapsible
                data['collapsed'] = element.collapsed
            
            render_data.append(data)
        
        return render_data
    
    def toggle_performance_overlay(self):
        """Toggle performance overlay visibility."""
        self.show_performance = not self.show_performance
    
    def set_tooltip(self, text: str):
        """Set tooltip text for hovered element."""
        if self.hovered_element:
            self.hovered_element.tooltip = text
