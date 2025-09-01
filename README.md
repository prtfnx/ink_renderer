# Ink Renderer

A simple 3D skeleton animation tool built with Python and OpenGL.

## Quick start

```bash
# Clone and setup
git clone https://github.com/prtfnx/ink_renderer.git
cd ink_renderer
pip install -r requirements.txt

# Run the demo
python demo.py
```

**Controls:**
- Left mouse + drag = rotate camera
- Mouse wheel = zoom in/out
- ESC = quit

## Requirments

- Python 3.8+
- A graphics card that supports OpenGL 3.3

The tool uses ModernGL for rendering and SDL3 for the window. 

## Structure

```
ink_render/
├── math/          # 3D math stuff (vectors, matrices)
├── skeleton/      # Bones, joints, animation
├── graphics/      # OpenGL rendering
└── interaction/   # Camera controls, picking
```

## License

MIT - do whatever you want with it.