"""Room: a wood-plank floor whose top face is at z = 0 and four painted walls around a LENGTH x WIDTH
interior centred on the origin; with `ceiling`, a painted slab resting on the walls' tops. Fixed."""

import generation.author as fa

# dimensions, m: LENGTH and WIDTH are set to fit the scene
LENGTH = 6.0            # interior along x
WIDTH = 6.0             # interior along y
WALL_H = 2.7            # wall height (dimensions skill: ceiling 2.40 to 2.70)
WALL_T = 0.12           # wall thickness (dimensions skill: 0.10 to 0.15)
FLOOR_T = 0.05          # floor slab thickness, below z = 0
CEILING_T = 0.12        # ceiling slab thickness, above WALL_H
PLANK_L, PLANK_W = 1.2, 0.18   # floor plank size (common knowledge)
# materials: colour (RGB) and density, kg/m3
FLOOR = ((0.64, 0.54, 0.40), 600.0)    # pale wood planks
WALL = ((0.80, 0.78, 0.72), 700.0)     # off-white paint

OUT_X, OUT_Y = LENGTH / 2 + WALL_T, WIDTH / 2 + WALL_T   # outer faces of the walls


def planks(nodes, links):
    nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.45
    coord = nodes.new("ShaderNodeTexCoord")
    brick = nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.5
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Mortar Size"].default_value = 0.0025
    brick.inputs["Brick Width"].default_value = PLANK_L
    brick.inputs["Row Height"].default_value = PLANK_W
    brick.inputs["Color1"].default_value = (*FLOOR[0], 1.0)
    brick.inputs["Color2"].default_value = (*(0.88 * c for c in FLOOR[0]), 1.0)
    brick.inputs["Mortar"].default_value = (*(0.55 * c for c in FLOOR[0]), 1.0)
    links.new(coord.outputs["Object"], brick.inputs["Vector"])
    return brick.outputs["Color"]


p = fa.parameters(ceiling=fa.Choice((False, True), False))
wood = fa.material("floor_planks", *FLOOR, shader=planks)
paint = fa.material("wall_paint", *WALL)

room = fa.part("room")
fa.box(room, "floor", (2 * OUT_X, 2 * OUT_Y, FLOOR_T), wood, at=(0, 0, -FLOOR_T / 2))
# front and back walls run the full outer length; the side walls fit between them
fa.panels(room, "walls", [
    ((0, -WIDTH / 2 - WALL_T / 2, WALL_H / 2), (2 * OUT_X, WALL_T, WALL_H)),
    ((0, WIDTH / 2 + WALL_T / 2, WALL_H / 2), (2 * OUT_X, WALL_T, WALL_H)),
    ((-LENGTH / 2 - WALL_T / 2, 0, WALL_H / 2), (WALL_T, WIDTH, WALL_H)),
    ((LENGTH / 2 + WALL_T / 2, 0, WALL_H / 2), (WALL_T, WIDTH, WALL_H))], paint)
if p.ceiling:
    fa.box(room, "ceiling", (2 * OUT_X, 2 * OUT_Y, CEILING_T), paint, at=(0, 0, WALL_H + CEILING_T / 2))
fa.export()
