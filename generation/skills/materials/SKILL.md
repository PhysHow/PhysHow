---
name: materials
description: "Use when an asset program gives its visuals materials with fa.material, and when the Cycles stills or the MuJoCo video show an object whose material or markings do not read. Covers the shader(nodes, links) contract and the Blender 5.2 Principled BSDF socket names; what MuJoCo shows (the baked Base Color only, which the policy observes) against what Cycles shows (every node); socket settings for wood, brushed and polished metal, matte and glossy plastic, glass and clear plastic, rubber, ceramic and cloth; labels, scale marks and polarity signs as shader masks or decal visuals; making copies of one kind tell apart; and the Bevel node and smooth shading that let highlights show an object's shape."
license: Apache-2.0
metadata: {source: "adapted from 3DCodeVerse (Apache-2.0)"}
---

# Materials

Each visual of an asset carries one material made by `fa.material(name, color, density, *, friction=None, shader=None)`. You choose its look so that the policy, which sees MuJoCo, can tell what each object is made of and which one it is, and so that the Cycles stills look like the real product.

## Two renderers, one material

- MuJoCo (the policy's observation, `video.mp4`, `stop.png`) shows `textures/<visual>.png`: the material's Base Color, baked by `fa.export()` into the visual's own UV atlas. It lights it with a headlight and adds the same specular highlight to every surface. Nothing else of the node tree reaches it.
- Cycles (`python -m generation.render <env> --stills`) renders `model.blend` with every node of the material.
- The asset controls neither renderer's lighting. Cycles always uses the studio of `generation/render/studio.py`: a uniform pale blue-grey sky at strength 0.6, one sun of 3 W/m² tilted 40° from straight down with 4° soft shadows, AgX "Medium High Contrast" at −0.3 EV, 12 light bounces. A metal mirrors that grey sky and the floor; there is nothing else to reflect.
- Consequence: the material and every mark that tells objects apart lives in the Base Color. Metallic, Roughness, Transmission Weight, IOR, Coat, Sheen, Anisotropic, Emission and Normal only change Cycles.

| What you set | MuJoCo | Cycles |
|---|---|---|
| Base Color | the colour, as is | diffuse colour; a metal's reflection colour; glass's transmitted tint |
| Metallic, Roughness, Coat, Sheen, Anisotropic, Specular IOR Level | no change: matte and glossy plastic of one colour look the same | the highlight and reflection |
| Transmission Weight, IOR | no change: glass shows as an opaque body of its Base Color | see-through with refraction |
| Emission Color, Emission Strength | no change: an LED shows its Base Color | glows and tints surfaces nearby (strength 8 tinted a puck 3 cm away) |
| Normal (Bump, Bevel node), smooth shading | no change | shading of edges and relief |
| Object Info `Random` | one texture per asset: every copy identical | differs per copy |

## The shader contract

- `shader(nodes, links)` gets the new material's node tree, which already holds `nodes["Principled BSDF"]` and `nodes["Material Output"]`, and returns the output socket that `fa.material` links into Base Color. With a `shader`, the `color` argument is ignored.
- Set every other socket inside the function on `nodes["Principled BSDF"].inputs[...]`. A constant colour comes from an RGB node.
- Colour values are linear. A swatch read off a photo or a hex code is sRGB: raise each channel to the power 2.2 (sRGB 0.5 becomes 0.22). Keep albedo between 0.02 (rubber, black plastic) and 0.85 (white ceramic, paper).
- One visual has one material. A second colour on a part is either a mask inside the shader or a second visual.

```python
def steel(nodes, links):
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.3
    rgb = nodes.new("ShaderNodeRGB")
    rgb.outputs["Color"].default_value = (0.55, 0.55, 0.57, 1.0)
    return rgb.outputs["Color"]

fa.material("steel", (0.55, 0.55, 0.57), 7850.0, shader=steel)
```

## Blender 5.2 node facts

- Principled BSDF inputs: `Base Color`, `Metallic`, `Roughness`, `IOR`, `Alpha`, `Normal`, `Diffuse Roughness`, `Subsurface Weight`, `Specular IOR Level`, `Specular Tint` (RGBA), `Anisotropic`, `Anisotropic Rotation`, `Tangent`, `Transmission Weight`, `Coat Weight`, `Coat Roughness`, `Coat IOR`, `Coat Tint`, `Sheen Weight`, `Sheen Roughness`, `Sheen Tint`, `Emission Color`, `Emission Strength`, `Thin Film Thickness`.
- The names `Specular`, `Transmission`, `Emission`, `Clearcoat`, `Subsurface`, `Sheen`, `Subsurface Color` and `Transmission Roughness` raise `KeyError`.
- Mix colours with `ShaderNodeMix` and `data_type = "RGBA"`; then `inputs["Factor"]`, `inputs["A"]`, `inputs["B"]` and `outputs["Result"]` pick the colour sockets.
- Noise, Wave, Checker and ColorRamp accept both `"Fac"` and `"Factor"` as the socket name.
- Texture coordinates: the Texture Coordinate node's `Object` output is the part frame in metres, the frame the shapes take `at` in, in both the bake and the render. A Mapping node with `Location` = minus the visual's centre puts a pattern relative to the visual. `Generated` spans the visual's bounding box from 0 to 1.
- `UV` is the unwrap `fa.export()` makes for the bake; UVs you author are overwritten. Map patterns and images by `Object` or `Generated`.
- The baked atlas has `sqrt(visual area) × 1024` pixels per side, rounded to a power of two between 64 and 4096: about 1 to 1.5 mm of surface per pixel. Scale ticks 1.2 mm wide came through on a 256 px atlas; detail finer than that blurs in MuJoCo.

## Materials

Socket values below rendered as named in Cycles in this studio; anything not listed stays at its default.

| Material | Base Color, linear | Other sockets | Pattern in Base Color |
|---|---|---|---|
| wood | light (0.42, 0.24, 0.11), dark (0.22, 0.11, 0.045) | Roughness 0.5 to 0.6 | Wave `RINGS`, Distortion 6, Detail 3, Scale 12 on `Object` through a Mapping scaled 0.15 along the grain: long rings; mix light and dark by its `Factor` |
| brushed metal | steel 0.5 to 0.62 grey | Metallic 1, Roughness 0.3, Anisotropic 0.6 | Noise on `Object` through a Mapping scaled 400 across the brushing and 2 along it: fine streaks mixing two greys 0.1 apart |
| polished metal | chrome or polished steel 0.8 grey | Metallic 1, Roughness 0.05 to 0.1 | none; smooth shading is required (see Shape) |
| matte plastic | the product colour | Roughness 0.6 to 0.7 | none |
| glossy plastic | the product colour | Roughness 0.1, Coat Weight 1 | none |
| glass | near white with a faint tint, 0.85 to 0.95 | Transmission Weight 1, IOR 1.5, Roughness 0 | none; smooth shading on round glass, or every facet refracts as a stripe |
| clear plastic | its tint at 0.5 to 0.9 | Transmission Weight 1, IOR 1.49, Roughness 0.05 to 0.1 | printed marks: a mask that also drives Transmission Weight to 0 where the ink is |
| rubber | 0.02 to 0.05 grey | Roughness 0.85 | none |
| glazed ceramic | 0.7 to 0.85 off-white or the glaze colour | Roughness 0.15, Coat Weight 1, Coat Roughness 0.03 | none |
| cloth | the dye colour | Roughness 0.9, Sheen Weight 0.2 to 0.4 | Checker on `Object` through a Mapping scaled 600 (a 0.8 mm weave) mixing two shades of the dye |

- Glass and clear plastic are opaque in MuJoCo; their Base Color is what the policy sees, so a glass's Base Color stays light: a dark Base Color makes dark-tinted glass in Cycles.
- Sheen Weight 1 turned a dark blue cloth pale blue in Cycles while MuJoCo kept it dark; 0.3 kept the two close.
- Two surfaces that differ only in Roughness, Metallic or Coat look identical to the policy; give objects the task tells apart different Base Colors or patterns.

## Markings

Markings that tell the real product apart (a label, scale marks, a polarity sign, a stripe) go into the Base Color where the policy sees them.

- Masks in the shader: Separate XYZ of the centred `Object` coordinates, then Math nodes. A band is `abs(x − c) < half`; a sign is a product of bands (a plus is the maximum of a horizontal and a vertical bar); ticks every `p` metres along z are `PINGPONG(z, p / 2) < w / 2`; a side is `y < 0`. Mix the ink colour over the base by the mask.
- Text and fine logos: a separate visual. A `FONT` curve (`bpy.data.curves.new(name, "FONT")`, `body`, `size`, `extrude`) turned into a mesh with `bpy.data.meshes.new_from_object`, laid 0.1 to 0.3 mm proud of the surface, `fa.visual` with an ink material and no collision piece of its own. Text of font size 12 mm, 0.4 mm thick, read in both renderers; the body's collision piece stays within V1's 1 mm of it.
- Marks narrower than about 1.5 mm blur or vanish in the baked atlas; scale ticks 1.2 mm wide were the finest that came through.
- An indicator lamp sets its Base Color to the lit colour, which MuJoCo shows, and adds `Emission Color` with an `Emission Strength` for Cycles: 8 glowed clearly in the studio.

## Copies of one kind

- Every scene object made from one asset directory shows the same texture in MuJoCo. Object Info `Random`, which varies per copy in Cycles, changes nothing there: three copies tinted by it were three hues in Cycles and one in MuJoCo.
- Copies that the task tells apart are separate asset directories, each with its own program and a different Base Color, pattern or marking.
- Copies the task treats as interchangeable come from one asset; slight variety among them goes into separate asset directories with Base Colors a few percent apart, never into Object Info.
- Within one asset, each visual is baked separately, so a pattern on `Object` coordinates already differs between visuals at different places.

## Shape: edges and smooth shading

- Real edges are rounded, and the rounding catches a highlight that shows the shape in Cycles. A Bevel node into `Normal` rounds every edge in the render without changing the mesh, V1 or the bake: `bevel = nodes.new("ShaderNodeBevel")`, `bevel.inputs["Radius"].default_value = 0.002`, then `links.new(bevel.outputs["Normal"], bsdf.inputs["Normal"])`. A 4 mm radius on a 6 cm box was clearly visible from 25 cm.
- With a Bump node as well, feed the Bevel output into the Bump's `Normal` input and the Bump into the BSDF.
- A geometric bevel (BEVEL modifier, rounded profiles) shows in both renderers; see the blender-forms skill for its collision pieces.
- The shapes and `fa.mesh_object` make flat-shaded meshes: a 64-sided cup shows vertical facet lines in Cycles, and round glass refracts each facet as a stripe. For round visuals call `obj.data.shade_smooth()` then `obj.data.set_sharp_from_angle(angle=math.radians(30))` before `fa.export()`; edges sharper than 30° stay crisp. MuJoCo computes its own normals and does not change.

## Checking your work

- `python -m generation.build <asset dir>` bakes the textures; open `textures/<visual>.png` to see exactly what the policy gets. A black or uniform texture means the colour or the marks did not reach Base Color.
- `python -m physhow.run <env>` writes `video.mp4`; its frames show the MuJoCo side. `python -m generation.render <env> --stills` writes the Cycles side into `results/0/stills/` from the same cameras.
- In both, name each object's material and read every marking the task depends on; tell apart every pair of objects the task treats differently.
