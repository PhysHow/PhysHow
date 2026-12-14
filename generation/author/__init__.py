"""Blender library an asset program imports to build one asset; `python -m generation.build <asset dir>`
runs the program, which declares parameters, builds parts and ends with `export()`:

    import generation.author as fa

    p = fa.parameters(height=fa.Length(0.08, 0.12, 0.1))
    m = fa.material("m", (0.6, 0.6, 0.6), 1150.0)
    body = fa.part("body")
    fa.revolve_shell(body, "shell", [(0.04, 0.0), (0.04, p.height)], 0.006, 0.008, m)
    fa.export()
"""

from .params import Choice, Count, Depends, Length, parameters
from .model import (Hinge, Mimic, Slide, bounds, collide, exclude, font, material, mesh_object, part,
                    site, visual)
from .shapes import (block, box, box_mesh, box_shell, capsule, cylinder, panels, revolve_shell,
                     revolve_solid, sides, sphere, sweep)
from .export import export
