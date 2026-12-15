"""Generate the labeled screenshots for the "Effects & Shading" docs page.

Renders a demo scene (5 Stanford bunnies receding into the distance) with an
offscreen viewer and captures it once per effect. Output goes to docs/_static/.

Run from anywhere:

    python docs/generate_screenshots.py

Requires `octarine` with an offscreen-capable backend plus `trimesh` and
`pillow`; downloads the bunny mesh from the trimesh repository.

Note: the "normal" effect is currently skipped because pygfx' NormalPass
renders black in offscreen mode (as of pygfx 0.16.0).
"""

from pathlib import Path

import numpy as np
import trimesh as tm
import trimesh.transformations as tf
import octarine as oc
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "_static"
W, H = 640, 400  # final image size
RW, RH = 800, 500  # requested canvas size (hidpi displays double this)

bunny = tm.load_remote("https://github.com/mikedh/trimesh/raw/main/models/bunny.ply")
if hasattr(bunny, "to_geometry"):
    bunny = bunny.to_geometry()
bunny.apply_translation(-bunny.centroid)
bunny.apply_transform(tf.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # stand upright
ext = bunny.extents.max()


def get_font(size=22):
    for candidate in ("/System/Library/Fonts/Helvetica.ttc", "Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def crop_window(img_arr, pad_frac=0.18):
    """Fixed-aspect crop window around non-black content."""
    nonblack = img_arr[..., :3].max(axis=2) > 10
    rows, cols = np.any(nonblack, axis=1), np.any(nonblack, axis=0)
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    h, w = img_arr.shape[:2]
    ch, cw = r1 - r0, c1 - c0
    r0, r1 = max(0, r0 - int(ch * pad_frac)), min(h, r1 + int(ch * pad_frac))
    c0, c1 = max(0, c0 - int(cw * pad_frac)), min(w, c1 + int(cw * pad_frac))
    # Expand the window to the target aspect ratio
    ch, cw = r1 - r0, c1 - c0
    aspect = W / H
    if cw / ch < aspect:  # too narrow -> widen
        extra = int(ch * aspect - cw)
        c0, c1 = max(0, c0 - extra // 2), min(w, c1 + extra // 2)
    else:  # too wide -> heighten
        extra = int(cw / aspect - ch)
        r0, r1 = max(0, r0 - extra // 2), min(h, r1 + extra // 2)
    return r0, r1, c0, c1


def make_tile(img_arr, window, text, size=(W, H), font_size=22, pad=8):
    """Crop, downscale and label a screenshot; returns a PIL image."""
    r0, r1, c0, c1 = window
    im = Image.fromarray(img_arr[r0:r1, c0:c1]).convert("RGB")
    im = im.resize(size, Image.LANCZOS)
    d = ImageDraw.Draw(im, "RGBA")
    font = get_font(font_size)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = 12, size[1] - th - 2 * pad - 12
    d.rounded_rectangle([x, y, x + tw + 2 * pad, y + th + 2 * pad], radius=6, fill=(0, 0, 0, 160))
    d.text((x + pad, y + pad - bbox[1]), text, font=font, fill=(255, 255, 255, 255))
    return im


def finalize(img_arr, window, text, name):
    """Crop, downscale, label and save a screenshot."""
    make_tile(img_arr, window, text).save(OUT / f"{name}.png", optimize=True)
    print(f"{name}.png saved")


def grab(v, n_predraw=2):
    for _ in range(n_predraw):
        v.canvas.draw()
    return np.asarray(v.screenshot(filename=None, alpha=False))


def make_scene():
    """Five bunnies stepping right and receding into the distance."""
    v = oc.Viewer(offscreen=True, size=(RW, RH))
    colors = ["#e15759", "#f28e2b", "#59a14f", "#4e79a7", "#b07aa1"]
    for i, c in enumerate(colors):
        m = bunny.copy()
        m.apply_translation((i * ext * 0.75, i * ext * 0.12, -i * ext * 1.5))
        v.add_mesh(m, name=f"bunny{i}", color=c)
    v.center_camera()
    return v


if __name__ == "__main__":
    # Baseline (also defines the crop window shared by all scene shots)
    v = make_scene()
    base = grab(v)
    window = crop_window(base)
    finalize(base, window, "no effect", "effects_baseline")
    v.close()

    # Post-processing effects (bloom cranked up - the default is barely visible)
    for eff, kwargs in [
        ("edl", {}),
        ("noise", {}),
        ("fog", {}),
        ("depth", {}),
        ("bloom", {"bloom_strength": 0.5}),
    ]:
        v = make_scene()
        v.add_effect(eff, **kwargs)
        finalize(grab(v), window, eff, f"effects_{eff}")
        v.close()

    # Ambient occlusion: the automatic radius is subtle on isolated convex
    # objects, so lean on `power` to deepen the creases it does find
    v = make_scene()
    v.set_ambient_occlusion(power=2)
    finalize(grab(v), window, "ambient occlusion", "effects_ao")
    v.close()

    # Colour bleeding: needs larger surfaces close together, which the bunnies
    # are not - so a scene of its own, with coloured blocks on a white floor
    v = oc.Viewer(offscreen=True, size=(RW, RH))
    v.set_bgcolor("w")
    floor = tm.creation.box((6, 0.1, 6))
    floor.apply_translation([0, -0.05, 0])
    v.add_mesh(floor, color="#eeeeee", name="floor")
    cube = tm.creation.box((1, 1, 1))
    cube.apply_translation([-0.9, 0.5, 0])
    v.add_mesh(cube, color="#e03030", name="cube")
    sphere = tm.creation.icosphere(subdivisions=4, radius=0.55)
    sphere.apply_translation([0.25, 0.55, 0.1])
    v.add_mesh(sphere, color="#f0f0f0", name="sphere")
    block = tm.creation.box((0.6, 1.6, 0.6))
    block.apply_translation([1.2, 0.8, -0.4])
    v.add_mesh(block, color="#2a9d3a", name="block")
    v.canvas.draw()  # octarine centres the camera on the first draw
    v.camera.show_object(v.scene, view_dir=(-0.15, -0.55, -1.0), up=(0, 1, 0), scale=0.45)
    v.set_ambient_occlusion(radius=0.8)
    before = grab(v)
    # `crop_window` looks for non-black pixels, i.e. not on white: the camera
    # framing above does the job instead
    full = (0, before.shape[0], 0, before.shape[1])
    finalize(before, full, "ambient occlusion", "effects_ao_bleed_before")
    v.set_ambient_occlusion(radius=0.8, bleed=1)
    finalize(grab(v), full, "bleed=1", "effects_ao_bleed")
    v.close()

    # Depth of field: autofocus snaps to the object nearest the view center;
    # extra pre-draws give the autofocus a depth frame to sample from
    v = make_scene()
    v.set_depth_of_field(aperture=140, snap_radius=250)
    finalize(grab(v, n_predraw=4), window, "depth of field", "effects_dof")
    v.close()

    # Outline: the overlapping bunnies are exactly the case this is for
    v = make_scene()
    v.set_outline(color="#000", thickness=2)
    finalize(grab(v), window, "outline", "effects_outline")
    v.close()

    # Halo: made for light backgrounds (e.g. figures for print), so these
    # three are on white - plain, black halo, and halo in the objects' colors
    for name, text, kwargs in [
        ("effects_halo_before", "white background", None),
        ("effects_halo", "halo", {}),
        ("effects_halo_auto", 'halo, color="auto"', {"color": "auto"}),
        ("effects_halo_gaps", 'behind="gap"', {"behind": "gap"}),
        (
            "effects_halo_gaps_only",
            'behind="gap", color=None',
            {"behind": "gap", "color": None},
        ),
    ]:
        v = make_scene()
        v.set_bgcolor("w")
        if kwargs is not None:
            v.set_halo(thickness=3, **kwargs)
        finalize(grab(v), window, text, name)
        v.close()

    # Hatching: also made for print, so on white - hatching over the colors,
    # and the two ink-only styles (with an outline to keep the edge). The
    # plain white-background shot is shared with the halos above.
    for name, text, kwargs in [
        ("effects_hatching", "hatching", {}),
        ("effects_hatching_ink", 'fill="white", + outline', {"fill": "white"}),
        (
            "effects_stippling_ink",
            'style="dots", fill="white", + outline',
            {"style": "dots", "fill": "white", "spacing": 4},
        ),
    ]:
        v = make_scene()
        v.set_bgcolor("w")
        v.set_hatching(**kwargs)
        if "fill" in kwargs:
            v.set_outline()
        finalize(grab(v), window, text, name)
        v.close()

    # Temporal accumulation: what it does best is detail thinner than a pixel
    # - a fan of thin rods, seen from afar. Taken from the frames on screen
    # (screenshots supersample instead, see `Viewer.screenshot`)
    v = oc.Viewer(offscreen=True, size=(RW, RH), shadows=False)
    v.set_bgcolor("w")
    for i in range(12):
        rod = tm.creation.cylinder(radius=0.006, height=3)
        # Cylinders run along z, i.e. towards the camera: lay them flat
        rod.apply_transform(tf.rotation_matrix(np.pi / 2, [1, 0, 0]))
        rod.apply_transform(tf.rotation_matrix(0.15 + 0.12 * i, [0, 0, 1]))
        rod.apply_translation([0.18 * i, 0, 0])
        v.add_mesh(rod, color=["#1f77b4", "#ff7f0e", "#2ca02c"][i % 3])
    v.set_view("XY")
    v.renderer.pixel_ratio = 1
    for _ in range(3):
        v.canvas.draw()
    before = np.asarray(v.renderer.snapshot())[..., :3]
    v.set_accumulation(frames=16)
    for _ in range(16):
        v.canvas.draw()
    after = np.asarray(v.renderer.snapshot())[..., :3]
    full = (0, before.shape[0], 0, before.shape[1])
    finalize(before, full, "single frame", "effects_accumulation_before")
    finalize(after, full, "set_accumulation()", "effects_accumulation")
    v.close()

    # Environment lighting: one tile per preset, plus the baseline. The
    # environment is shown as the background so that the lighting and the
    # backdrop agree, and tone mapped so the highlights do not just clip.
    from octarine.shaders import ENVIRONMENT_PRESETS

    for preset in ENVIRONMENT_PRESETS:
        v = make_scene()
        v.set_environment(preset, show_background=True, roughness=0.35)
        v.set_tonemapping("aces")
        finalize(grab(v), window, f"environment = {preset}", f"effects_env_{preset}")
        v.close()

    # Tone mapping: the same (deliberately over-exposed) environment-lit
    # scene through each curve, to show what the roll-off buys you
    for mode in ("none", "reinhard", "aces", "filmic"):
        v = make_scene()
        v.set_environment("studio", show_background=True, roughness=0.2, metalness=0.5)
        v.set_tonemapping(mode, exposure=2.5)
        finalize(grab(v), window, f"tonemap = {mode}", f"effects_tonemap_{mode}")
        v.close()

    # Matcaps: one tile per preset, on a single bunny
    from octarine.shaders import MATCAP_PRESETS

    for preset in MATCAP_PRESETS:
        v = oc.Viewer(offscreen=True, size=(RW, RH))
        v.add_mesh(bunny.copy(), name="bunny", color="#4e79a7")
        v.center_camera()
        mc_window = crop_window(grab(v))  # needs the black background to find the mesh
        # This one is built for light backgrounds - on black it would only
        # show a pale blob, which is not what it looks like in use
        if preset == "toon_light":
            v.set_bgcolor("#e8e8e8")
        v.set_matcap(preset)
        finalize(grab(v), mc_window, f"matcap = {preset}", f"effects_matcap_{preset}")
        v.close()

    # Silhouette: single bunny, before/after
    v = oc.Viewer(offscreen=True, size=(RW, RH))
    v.add_mesh(bunny.copy(), name="bunny", color="#4e79a7")
    v.center_camera()
    before = grab(v)
    sil_window = crop_window(before)
    finalize(before, sil_window, "silhouette off", "effects_silhouette_before")
    v.set_silhouette(3)
    finalize(grab(v), sil_window, "silhouette = 3", "effects_silhouette_after")
    v.close()

    # Subsurface scattering: single bunny, before/after. The effect is driven
    # by light coming from *behind* the object, so the default rig's (weak)
    # back light is boosted and the front key light dimmed to match.
    v = oc.Viewer(offscreen=True, size=(RW, RH))
    v.add_mesh(bunny.copy(), name="bunny", color="#c8c8c8")
    v.center_camera()
    key, back = v._static_lights
    key.intensity, back.intensity = 1.0, 8.0
    before = grab(v)
    sss_window = crop_window(before)
    finalize(before, sss_window, "subsurface off", "effects_subsurface_before")
    v.set_subsurface(1.5, scatter_color="#c04030", thickness=0.6)
    finalize(grab(v), sss_window, "subsurface = 1.5", "effects_subsurface_after")
    v.close()

    # Background gradients: one tile per preset, as a contact sheet. The whole
    # frame is kept (no crop) - the gradient is defined relative to the canvas,
    # so cropping would show a different gradient than the one rendered.
    from octarine.shaders import BACKGROUND_PRESETS

    v = oc.Viewer(offscreen=True, size=(RW, RH))
    v.add_mesh(bunny.copy(), name="bunny", color="#9DA2A6")  # neutral grey
    v.center_camera()
    v.camera.zoom = 0.6  # leave some backdrop around the object
    cols, rows = 3, 2
    tw, th = W // 2, H // 2
    sheet = Image.new("RGB", (cols * tw, rows * th))
    for i, preset in enumerate(BACKGROUND_PRESETS):
        v.set_bg_gradient(preset)
        img = grab(v)
        window = (0, img.shape[0], 0, img.shape[1])
        tile = make_tile(img, window, preset, size=(tw, th), font_size=15, pad=5)
        sheet.paste(tile, ((i % cols) * tw, (i // cols) * th))
    v.close()
    sheet.save(OUT / "background_presets.png", optimize=True)
    print("background_presets.png saved")

    print("done")
