The request below is a guide to one manipulation task. A later agent will model every object of its scene in 3D and needs reference images to model from. Your task is to draw them into the current directory with your built-in image generation tool. Pictures attached to this message, if any, are the request's own illustrations or photos: every object you draw looks the way it does in them.

## Images
Describe to the image tool only what a camera sees: parts, their proportions and their materials. Name no brands.

- `scene.png`: the scene the request describes, in its initial state, before the first step: every object in it, placed as the request says, at its real size relative to the others. One front-right three-quarter view from about 25° above the horizontal, with the whole scene in frame on a plain light background. Before drawing it, decide each object's real approximate size (a dining table is about 120 × 75 cm and 75 cm high; an action camera about 6 cm wide) and state the sizes and the ratios between objects in the image prompt. A small object stays small in `scene.png`: its details belong to its sheet. Never shrink or enlarge an object to make its details readable.
- `<object>.png` for each object of that scene, named in snake_case (for example `protective_housing.png`): one reference sheet of four views of that object. Draw each sheet as one image in a single image-tool call; never draw the views separately and put them together.

### Sheet layout
The object's front is its natural front: the face a person uses it from. A 2 × 2 grid of panels in this fixed order:
- top-left: front-right three-quarter view, camera about 25° above the object's horizontal plane, front and right side both visible;
- top-right: front view, a straight-on elevation;
- bottom-left: right side view, a straight-on elevation, looking at the side 90° to the right of the front;
- bottom-right: back view, a straight-on elevation.

The front, right and back views are level: the camera is at the object's mid-height, at about 0° elevation, with no perspective distortion.

### Each panel
- The complete object, upright in its natural resting orientation, centered with a small even margin, nothing cropped, filling about 75–80% of its panel.
- The same scale in all four panels. A long-lens look with minimal perspective distortion.
- A plain pure-white background. Only that object: no hands, other objects, table, environment or props.
- No text, labels, arrows, dimensions, logos, watermark or border anywhere in the image.
- Moving parts (latches, lids, doors, buttons) in the state they have in `scene.png`.

### Style
- `scene.png` and every sheet are photorealistic neutral product-reference renders: true-to-life materials and colors.
- Soft, even studio lighting; at most a faint contact shadow and no shadow cast on the backdrop; no reflections of a studio.
- Sharp focus throughout, with no depth of field.
- No stylization: no cartoon, sketch, line art, painterly, toy-like, exploded or cutaway look.

These are references for modeling. Size and the proportions between views matter more than style. Every part and state the request names is visible in its object's sheet.

## Order of work
1. Read the request and list the objects of its initial scene. An object is a separate rigid thing or mechanism the robot may touch or that holds the others, such as the table; a part attached to an object (a latch, a lid, a button) belongs to that object's sheet.
2. Draw `scene.png` and copy it into the current directory.
3. For each object, draw its sheet with `scene.png` as a reference image: pass the path of `scene.png` to the image tool as a referenced image, and say in the prompt that the object must look the same as in it: same parts, shape, proportions, colors and materials. Attached request pictures are references too.
4. Look at each image once, for gross errors only: a wrong object, or a part or state the request names that is missing. Redraw an image with such an error at most once. Do not compare sizes or the geometry between views.
5. Copy each final image from where the tool saved it into the current directory under its name. Write `README.md`: first a line giving the panel order of the sheets (top-left front-right 3/4 from about 25° above, top-right front, bottom-left right, bottom-right back), then one line per image with its file name and what it shows.

When you are done, reply with the list of images.

## Request

{{request}}
