"""Tests for the environment (IBL), tone mapping, outline, halo, hatching and matcap effects."""

import os
import pytest
import warnings
import numpy as np
import pygfx as gfx
import trimesh as tm
import octarine as oc

from conftest import slider_ticks, slider_value

from octarine.shaders.environment import _light_solid_angle
from octarine.shaders.matcap import _softbox_irradiance
from octarine.shaders import (
    ENVIRONMENT_PRESETS,
    MATCAP_PRESETS,
    TONEMAP_MODES,
    HaloPass,
    HatchingPass,
    MatcapMeshMaterial,
    OutlinePass,
    ToneMappingPass,
    cube_directions,
    environment_radiance,
    make_matcap,
    matcap_texture,
    procedural_env_map,
)

# The GUI tests below must not try to open a window
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture()
def viewer():
    v = oc.Viewer(offscreen=True, size=(300, 300))
    yield v
    v.close()


@pytest.fixture()
def scene_viewer(viewer):
    """A viewer with two overlapping meshes of similar color."""
    sphere = tm.creation.icosphere(subdivisions=3, radius=0.8)
    viewer.add_mesh(sphere, color=(0.6, 0.65, 0.8), name="sphere")
    box = tm.creation.box((1.0, 1.0, 1.0))
    box.apply_translation([0.9, -0.5, 0.3])
    viewer.add_mesh(box, color=(0.6, 0.62, 0.75), name="box")
    return viewer


def _render(viewer):
    """Render the scene and return the image as (H, W, 3) floats."""
    return np.asarray(viewer.screenshot(filename=None, alpha=False))[..., :3].astype(
        float
    )


# --- Environment ------------------------------------------------------------


def test_cube_directions():
    dirs = cube_directions(8)
    assert dirs.shape == (6, 8, 8, 3)
    assert np.allclose(np.linalg.norm(dirs, axis=-1), 1)

    # Every face must point predominantly along its own axis. Note the x
    # flip: pygfx negates x when sampling, so world +x lives on the -X face.
    axes = [(0, -1), (0, 1), (1, 1), (1, -1), (2, 1), (2, -1)]
    for face, (axis, sign) in enumerate(axes):
        assert np.all(np.sign(dirs[face, ..., axis]) == sign), face
        others = [a for a in range(3) if a != axis]
        assert np.all(
            np.abs(dirs[face][..., axis, None]) >= np.abs(dirs[face][..., others])
        ), face


def test_environment_radiance_directions():
    """Softboxes must show up in the direction they were placed."""
    env = dict(
        sky="#000",
        horizon="#000",
        ground="#000",
        lights=(
            dict(direction=(0, 1, 0), color="#f00", intensity=1.0, angle=20),
            dict(direction=(1, 0, 0), color="#0f0", intensity=1.0, angle=20),
            dict(direction=(0, 0, 1), color="#00f", intensity=1.0, angle=20),
        ),
    )
    probes = np.array(
        [(0, 1, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0)], dtype=np.float32
    )
    radiance = environment_radiance(probes, env)
    assert np.argmax(radiance[0]) == 0  # up   -> red
    assert np.argmax(radiance[1]) == 1  # right-> green
    assert np.argmax(radiance[2]) == 2  # front-> blue
    assert np.allclose(radiance[3], 0)  # down -> nothing


def test_environment_gradient():
    """The sky gradient must run from `ground` through `horizon` to `sky`."""
    env = dict(sky="#fff", horizon="#888", ground="#000", lights=())
    radiance = environment_radiance(
        np.array([(0, 1, 0), (0, 0, 1), (0, -1, 0)], dtype=np.float32), env
    )
    assert radiance[0].mean() > radiance[1].mean() > radiance[2].mean()


def _sphere_directions(n=200_000):
    """Roughly evenly spaced directions, each covering 4*pi/n steradians."""
    i = np.arange(n) + 0.5
    y = 1 - 2 * i / n
    radius = np.sqrt(1 - y * y)
    theta = np.pi * (1 + 5**0.5) * i
    return np.stack(
        [np.cos(theta) * radius, y, np.sin(theta) * radius], axis=-1
    ).astype(np.float32)


@pytest.mark.parametrize(
    "light",
    [
        dict(direction=(0, 0, 1), angle=20),
        dict(direction=(0, 0, 1), angle=10, length=60),
        dict(direction=(0, 1, 0), angle=15, length=90, roll=30),
    ],
)
def test_light_solid_angle(light):
    """`_light_solid_angle` must agree with integrating the light out."""
    directions = _sphere_directions()
    radiance = environment_radiance(
        directions,
        dict(sky="#000", horizon="#000", ground="#000",
             lights=[dict(light, color="#fff", intensity=1.0, softness=0.0)]),
    )
    integrated = radiance[:, 0].sum() * 4 * np.pi / len(directions)
    assert integrated == pytest.approx(_light_solid_angle(light), rel=1e-2)


def test_tube_light_is_elongated():
    """`length` stretches a softbox along its axis; `roll` turns that axis."""
    disc = dict(direction=(0, 0, 1), color="#fff", intensity=1.0, angle=5,
                softness=0.0)
    tube = dict(disc, length=60)

    def lit(light, direction):
        env = dict(sky="#000", horizon="#000", ground="#000", lights=[light])
        return float(environment_radiance(np.array([direction], np.float32), env)[0, 0])

    # 20 degrees to the side of straight ahead, horizontally and vertically
    side = (np.sin(np.radians(20)), 0.0, np.cos(np.radians(20)))
    above = (0.0, np.sin(np.radians(20)), np.cos(np.radians(20)))
    assert lit(disc, side) == 0 and lit(disc, above) == 0
    assert lit(tube, side) > 0 and lit(tube, above) == 0
    # Rolling it a quarter turn swaps the two
    rolled = dict(tube, roll=90)
    assert lit(rolled, side) == 0 and lit(rolled, above) > 0


def test_light_length_errors():
    with pytest.raises(ValueError, match="length"):
        environment_radiance(
            np.array([(0, 0, 1)], np.float32),
            dict(lights=[dict(direction=(0, 0, 1), length=-1)]),
        )


def test_big_softbox_wraps_around_the_terminator():
    """A large source keeps lighting a surface past 90 degrees; a point does not."""
    cosines = np.array([0.0, -0.15], dtype=np.float64)
    small = _softbox_irradiance(dict(angle=3, softness=0.0), cosines)
    big = _softbox_irradiance(dict(angle=60, softness=0.0), cosines)
    assert small[0] < 1e-3 and small[1] == 0
    assert big[0] > 0.2 and big[1] > 0.05
    # ... and it must not invent energy: over the whole sphere both deliver
    # the same total, namely solid angle x pi
    fine = np.linspace(-1, 1, 20001)
    for light in (dict(angle=3, softness=0.0), dict(angle=60, softness=0.0)):
        total = np.trapezoid(_softbox_irradiance(light, fine), fine) * 2 * np.pi
        assert total == pytest.approx(_light_solid_angle(light) * np.pi, rel=1e-2)


@pytest.mark.parametrize("preset", list(ENVIRONMENT_PRESETS))
def test_environment_presets_are_calibrated(preset):
    """No preset may blow out a white diffuse surface on its own.

    pygfx reads the diffuse irradiance off the smallest mip level, i.e. the
    average of each cube face, so that is what has to stay below 1.
    """
    radiance = environment_radiance(cube_directions(32), preset)
    face_means = radiance.mean(axis=(1, 2)) @ [0.2126, 0.7152, 0.0722]
    assert face_means.max() < 1.0
    # ... but it does have to be high dynamic range somewhere, else there is
    # nothing for the highlights (or bloom, or tone mapping) to work with
    assert radiance.max() > 1.0


def test_procedural_env_map():
    env_map = procedural_env_map("studio", resolution=32)
    assert isinstance(env_map, gfx.TextureMap)
    assert env_map.texture.size == (32, 32, 6)
    assert env_map.texture.generate_mipmaps
    assert env_map.preset == "studio"

    # Overriding a property makes it a custom environment
    assert procedural_env_map("studio", resolution=32, intensity=2).preset is None
    assert procedural_env_map("studio", resolution=32, rotation=90).preset is None


def test_procedural_env_map_errors():
    with pytest.raises(ValueError, match="Unknown environment preset"):
        procedural_env_map("nope")
    with pytest.raises(ValueError, match="Unknown environment propert"):
        procedural_env_map("studio", bogus=1)
    with pytest.raises(ValueError, match="resolution"):
        procedural_env_map("studio", resolution=2)


def test_environment_rotation():
    """Rotating the environment must move the highlight, not remove it."""
    plain = procedural_env_map("studio", resolution=32)
    turned = procedural_env_map("studio", resolution=32, rotation=90)
    a = np.asarray(plain.texture.data, dtype=np.float32)
    b = np.asarray(turned.texture.data, dtype=np.float32)
    assert not np.allclose(a, b)
    assert a.max() == pytest.approx(b.max(), rel=0.2)


def test_set_environment(scene_viewer):
    scene_viewer.set_environment("studio")
    assert scene_viewer.environment is not None
    assert scene_viewer.scene.environment is scene_viewer.environment

    # Plain Phong meshes are converted so they can be lit in full ...
    material = scene_viewer.objects["sphere"][0].material
    assert isinstance(material, gfx.MeshStandardMaterial)
    assert material.roughness == pytest.approx(0.4)
    # ... and keep their color
    assert material.color.rgba == pytest.approx((0.6, 0.65, 0.8, 1.0), abs=1e-6)

    # Meshes added afterwards get the same treatment - on the next frame, that
    # is (see `Viewer._refresh_scene`)
    scene_viewer.add_mesh(tm.creation.icosphere(subdivisions=2), color="w", name="late")
    scene_viewer.canvas.draw()
    assert isinstance(scene_viewer.objects["late"][0].material, gfx.MeshStandardMaterial)

    # Switching it off restores everything
    scene_viewer.set_environment(None)
    assert scene_viewer.environment is None and scene_viewer.scene.environment is None
    assert isinstance(scene_viewer.objects["sphere"][0].material, gfx.MeshPhongMaterial)
    assert not isinstance(scene_viewer.objects["sphere"][0].material, gfx.MeshStandardMaterial)


def test_set_environment_no_pbr(scene_viewer):
    """Without the conversion, meshes only get a reflection."""
    scene_viewer.set_environment("studio", pbr=False, reflectivity=0.5)
    material = scene_viewer.objects["sphere"][0].material
    assert isinstance(material, gfx.MeshPhongMaterial)
    assert material.env_map is scene_viewer.environment
    assert material.reflectivity == pytest.approx(0.5)

    scene_viewer.set_environment(None)
    assert scene_viewer.objects["sphere"][0].material.env_map is None


def test_set_environment_updates_settings(scene_viewer):
    """Calling it again must re-tune the materials, not just swap the map."""
    scene_viewer.set_environment("studio", roughness=0.2, metalness=0.1)
    material = scene_viewer.objects["sphere"][0].material
    assert material.roughness == pytest.approx(0.2)

    scene_viewer.set_environment("neon", roughness=0.8, metalness=0.9)
    material = scene_viewer.objects["sphere"][0].material
    assert material.roughness == pytest.approx(0.8)
    assert material.metalness == pytest.approx(0.9)


def test_environment_and_matcap_interact(scene_viewer):
    """The two both swap materials, so they have to hand over cleanly."""
    # Environment first, then a matcap on top of it
    scene_viewer.set_environment("studio")
    scene_viewer.set_matcap("gold")
    assert isinstance(scene_viewer.objects["sphere"][0].material, MatcapMeshMaterial)

    # Removing the environment must leave the matcap alone ...
    scene_viewer.set_environment(None)
    assert isinstance(scene_viewer.objects["sphere"][0].material, MatcapMeshMaterial)
    # ... and removing the matcap must land back on the original material,
    # not on the one the environment installed in between
    scene_viewer.set_matcap(None)
    assert type(scene_viewer.objects["sphere"][0].material) is gfx.MeshPhongMaterial

    # The other way round: a mesh coming out of a matcap while an
    # environment is on has to be lit by it
    scene_viewer.set_matcap("clay")
    scene_viewer.set_environment("neon")
    assert isinstance(scene_viewer.objects["sphere"][0].material, MatcapMeshMaterial)
    scene_viewer.set_matcap(None)
    assert isinstance(
        scene_viewer.objects["sphere"][0].material, gfx.MeshStandardMaterial
    )


def test_effects_survive_cycling(scene_viewer):
    """Switching everything on and off repeatedly must not accumulate."""
    lights = [light.intensity for light in scene_viewer.lights]
    for _ in range(3):
        scene_viewer.set_environment("studio")
        scene_viewer.set_matcap("gold")
        scene_viewer.set_outline()
        scene_viewer.set_halo()
        scene_viewer.set_hatching()
        scene_viewer.set_tonemapping()
        scene_viewer.set_environment(None)
        scene_viewer.set_matcap(None)
        scene_viewer.set_outline(False)
        scene_viewer.set_halo(False)
        scene_viewer.set_hatching(False)
        scene_viewer.set_tonemapping(None)

    assert type(scene_viewer.objects["sphere"][0].material) is gfx.MeshPhongMaterial
    assert [light.intensity for light in scene_viewer.lights] == pytest.approx(lights)
    names = [type(p).__name__ for p in scene_viewer.renderer.effect_passes]
    assert names.count("OutlinePass") == 1
    assert names.count("HaloPass") == 1
    assert names.count("HatchingPass") == 1
    assert "ToneMappingPass" not in names


def test_set_environment_keeps_effect_materials(scene_viewer):
    """Silhouette/subsurface materials must not be swapped out from under us."""
    from octarine.shaders import SilhouetteMeshMaterial, SubsurfaceMeshMaterial

    scene_viewer.set_silhouette(3, objects="sphere")
    scene_viewer.set_subsurface(1.0, objects="box")
    scene_viewer.set_environment("studio")
    assert isinstance(scene_viewer.objects["sphere"][0].material, SilhouetteMeshMaterial)
    assert isinstance(scene_viewer.objects["box"][0].material, SubsurfaceMeshMaterial)
    # ... but they do pick up a reflection
    assert scene_viewer.objects["sphere"][0].material.env_map is scene_viewer.environment


def test_set_environment_dims_lights(scene_viewer):
    before = [light.intensity for light in scene_viewer.lights]
    scene_viewer.set_environment("studio", dim_lights=0.5)
    assert [light.intensity for light in scene_viewer.lights] == pytest.approx(
        [i * 0.5 for i in before]
    )

    # Changing environment must not dim them a second time
    scene_viewer.set_environment("neon", dim_lights=0.5)
    assert [light.intensity for light in scene_viewer.lights] == pytest.approx(
        [i * 0.5 for i in before]
    )

    scene_viewer.set_environment(None)
    assert [light.intensity for light in scene_viewer.lights] == pytest.approx(before)


def test_set_environment_background(scene_viewer):
    scene_viewer.set_environment("sunset", show_background=True)
    assert isinstance(scene_viewer._background.material, gfx.BackgroundSkyboxMaterial)
    # The background must actually be drawn, not just set
    assert _render(scene_viewer)[5, 5].sum() > 10

    scene_viewer.set_environment(None)
    assert isinstance(scene_viewer._background.material, gfx.BackgroundMaterial)


def test_set_environment_changes_the_image(scene_viewer):
    before = _render(scene_viewer)
    scene_viewer.set_environment("neon", roughness=0.2, metalness=0.8)
    assert not np.allclose(before, _render(scene_viewer))


# --- Tone mapping -----------------------------------------------------------


@pytest.mark.parametrize("mode", TONEMAP_MODES)
def test_tonemapping_modes_render(scene_viewer, mode):
    scene_viewer.set_environment("studio", show_background=True)
    scene_viewer.set_tonemapping(mode, exposure=2.0)
    assert scene_viewer._tonemap_pass.mode == mode
    image = _render(scene_viewer)
    assert np.isfinite(image).all() and image.max() > 0


def test_tonemapping_prevents_clipping(scene_viewer):
    """The whole point: highlights must stop being flat white."""
    scene_viewer.set_environment("studio", roughness=0.15, metalness=0.4)
    scene_viewer.exposure = 4.0  # deliberately far too bright

    scene_viewer.set_tonemapping("none", exposure=4.0)
    clipped_off = (_render(scene_viewer).max(axis=-1) >= 255).mean()

    scene_viewer.set_tonemapping("aces", exposure=4.0)
    clipped_on = (_render(scene_viewer).max(axis=-1) >= 255).mean()

    assert clipped_off > 0.02
    assert clipped_on < clipped_off / 10


def test_exposure_property(viewer):
    assert viewer.exposure == 1.0

    # Setting it switches tone mapping on
    viewer.exposure = 2.0
    assert viewer._tonemap_pass is not None
    assert viewer.exposure == 2.0
    assert viewer._tonemap_pass.stops == pytest.approx(1.0)

    viewer.set_tonemapping(None)
    assert viewer._tonemap_pass is None
    assert viewer.exposure == 1.0


def test_tonemapping_errors(viewer):
    with pytest.raises(ValueError, match="Unknown tone mapping mode"):
        viewer.set_tonemapping("nope")
    with pytest.raises(ValueError, match="exposure"):
        ToneMappingPass(exposure=-1)
    with pytest.raises(ValueError, match="white_point"):
        ToneMappingPass(white_point=0)


def test_exposure_brightens(scene_viewer):
    scene_viewer.set_tonemapping("none", exposure=0.5)
    dark = _render(scene_viewer).mean()
    scene_viewer.set_tonemapping("none", exposure=1.5)
    assert _render(scene_viewer).mean() > dark


# --- Outline ----------------------------------------------------------------


def test_set_outline(scene_viewer):
    before = _render(scene_viewer)
    scene_viewer.set_outline(color="#fff", thickness=2)
    after = _render(scene_viewer)
    assert not np.allclose(before, after)
    assert scene_viewer._outline_pass.thickness == 2

    # A white outline must add bright pixels the plain render does not have
    assert (after.min(axis=-1) > 240).sum() > (before.min(axis=-1) > 240).sum()

    scene_viewer.set_outline(False)
    assert not scene_viewer._outline_pass.enabled
    assert np.allclose(before, _render(scene_viewer))


def test_outline_debug_mode(scene_viewer):
    """In debug mode the image is the edge mask: white lines on black."""
    scene_viewer.set_outline(debug=True)
    image = _render(scene_viewer)
    assert image.max() > 200  # there are edges
    assert (image.max(axis=-1) < 10).mean() > 0.5  # and mostly background
    # The mask is greyscale
    assert np.allclose(image[..., 0], image[..., 1])


def test_outline_thickness(scene_viewer):
    """A thicker outline must cover more pixels."""
    counts = []
    for thickness in (1, 3):
        scene_viewer.set_outline(thickness=thickness, debug=True)
        counts.append((_render(scene_viewer).max(axis=-1) > 128).sum())
    assert counts[1] > counts[0]


def test_outline_creases(scene_viewer):
    """Switching creases off must leave fewer edges than leaving them on."""
    scene_viewer.set_outline(debug=True, normal_threshold=0.3)
    with_creases = (_render(scene_viewer).max(axis=-1) > 128).sum()
    scene_viewer.set_outline(debug=True, normal_threshold=0)
    assert (_render(scene_viewer).max(axis=-1) > 128).sum() <= with_creases


@pytest.mark.parametrize("camera", ["ortho", "perspective"])
def test_outline_cameras(camera):
    """Both camera types must produce outlines (they scale differently)."""
    v = oc.Viewer(offscreen=True, size=(200, 200), camera=camera)
    v.add_mesh(tm.creation.icosphere(subdivisions=3), color="w")
    v.set_outline(debug=True)
    assert (_render(v).max(axis=-1) > 128).sum() > 50
    v.close()


def test_outline_errors(viewer):
    with pytest.raises(ValueError, match="thickness"):
        OutlinePass(viewer.camera, thickness=0)
    with pytest.raises(ValueError, match="depth_threshold"):
        OutlinePass(viewer.camera, depth_threshold=0)
    with pytest.raises(ValueError, match="normal_threshold"):
        OutlinePass(viewer.camera, normal_threshold=3)


# --- Halo -------------------------------------------------------------------


def _erode(mask, n):
    """Shrink a boolean mask by `n` pixels."""
    for _ in range(n):
        mask = (
            mask
            & np.roll(mask, 1, 0)
            & np.roll(mask, -1, 0)
            & np.roll(mask, 1, 1)
            & np.roll(mask, -1, 1)
        )
    return mask


def _object_mask(viewer, erode=2, **screenshot_kwargs):
    """Pixels covered by an object, minus a margin along their edges.

    Taken from the alpha channel of a transparent screenshot, which is 0
    wherever there is only background. The margin keeps anti-aliased edge
    pixels out, which a halo next to them legitimately bleeds into.
    `screenshot_kwargs` go to `Viewer.screenshot`.

    """
    halo = viewer._halo_pass
    if halo is not None:
        halo.enabled = False
    image = viewer.screenshot(filename=None, alpha=True, **screenshot_kwargs)
    if halo is not None:
        halo.enabled = True
    return _erode(np.asarray(image)[..., 3] == 255, erode)


@pytest.fixture()
def sphere_viewer(viewer):
    """A single pale sphere on white - the case halos are made for."""
    viewer.set_bgcolor("w")
    viewer.add_mesh(tm.creation.icosphere(subdivisions=3, radius=0.8), color="#ffbb78")
    return viewer


def test_set_halo(sphere_viewer):
    before = _render(sphere_viewer)
    sphere_viewer.set_halo(thickness=3)
    after = _render(sphere_viewer)
    assert sphere_viewer._halo_pass.thickness == 3

    # A black halo on white must add dark pixels the plain render does not have
    assert (after.max(axis=-1) < 40).sum() > (before.max(axis=-1) < 40).sum() + 100

    sphere_viewer.set_halo(False)
    assert not sphere_viewer._halo_pass.enabled
    assert np.allclose(before, _render(sphere_viewer))


def test_halo_spares_the_object(sphere_viewer):
    """The halo grows outwards only: the object itself must be untouched."""
    before = _render(sphere_viewer)
    sphere_viewer.set_halo(thickness=4)
    after = _render(sphere_viewer)
    inside = _object_mask(sphere_viewer)
    assert inside.sum() > 1000
    assert np.abs(after[inside] - before[inside]).max() < 2

    # ... whereas an outline does draw over the object's edge pixels
    sphere_viewer.set_halo(False)
    sphere_viewer.set_outline(thickness=4, normal_threshold=0)
    outlined = _render(sphere_viewer)
    assert np.abs(outlined[inside] - before[inside]).max() > 50


def test_halo_debug_mode(sphere_viewer):
    """In debug mode the image is the halo mask: white on black."""
    sphere_viewer.set_halo(debug=True)
    image = _render(sphere_viewer)
    assert image.max() > 200  # there is a halo
    assert (image.max(axis=-1) < 10).mean() > 0.5  # and mostly nothing
    assert np.allclose(image[..., 0], image[..., 1])


def test_halo_thickness(sphere_viewer):
    """A thicker halo must cover more pixels."""
    counts = []
    for thickness in (1, 4):
        sphere_viewer.set_halo(thickness=thickness, debug=True)
        counts.append((_render(sphere_viewer).max(axis=-1) > 128).sum())
    assert counts[1] > 2 * counts[0]


def test_halo_softness(sphere_viewer):
    """A soft halo fades out: fewer fully dark pixels, same reach."""
    sphere_viewer.set_halo(thickness=6, debug=True)
    hard = _render(sphere_viewer).max(axis=-1)
    sphere_viewer.set_halo(thickness=6, softness=1, debug=True)
    soft = _render(sphere_viewer).max(axis=-1)
    assert (soft > 240).sum() < 0.5 * (hard > 240).sum()
    assert (soft > 10).sum() == pytest.approx((hard > 10).sum(), rel=0.2)


def _crossing_scene(viewer, z=2.0, color="#444"):
    """A box passing in front of (or behind) a sphere, well clear in depth.

    Where two objects merely intersect there is no step in depth, and
    rightly no halo either - hence the gap between them.
    """
    viewer.set_bgcolor("w")
    viewer.add_mesh(tm.creation.icosphere(subdivisions=3, radius=0.8), color=color)
    box = tm.creation.box((1.0, 1.0, 1.0))
    box.apply_translation([0.7, -0.4, z])
    viewer.add_mesh(box, color=color)
    return viewer


@pytest.mark.parametrize("behind", [-2.0, 2.0])
def test_halo_on_objects_behind(viewer, behind):
    """Overlaps take a halo on the object behind - unless switched off."""
    _crossing_scene(viewer, z=behind, color="w")

    viewer.set_halo(thickness=3, debug=True)
    inside = _object_mask(viewer)
    on_objects = (_render(viewer)[inside].max(axis=-1) > 128).sum()
    assert on_objects > 100

    viewer.set_halo(thickness=3, behind="none", debug=True)
    assert (_render(viewer)[inside].max(axis=-1) > 128).sum() == 0


@pytest.fixture()
def crossing_viewer(viewer):
    """A dark box passing in front of a dark sphere."""
    return _crossing_scene(viewer)


def _gap_pixels(viewer, **halo):
    """Pixels a halo with `behind="gap"` cuts into the sphere.

    Returns them along with the renders without and with the halo, and the
    pixels the objects cover (including their anti-aliased edges).
    """
    covered = _object_mask(viewer, erode=0)
    viewer.set_halo(False)
    plain = _render(viewer)
    viewer.set_halo(behind="gap", thickness=3, **halo)
    gapped = _render(viewer)
    gaps = _erode(covered, 2) & (np.abs(gapped - plain).max(-1) > 40)
    return gaps, plain, gapped, covered


def test_halo_gaps(crossing_viewer):
    """Where the box crosses the sphere, the sphere gets a white gap."""
    gaps, plain, gapped, covered = _gap_pixels(crossing_viewer)
    assert gaps.sum() > 100
    assert np.median(gapped[gaps]) > 240  # the white background

    # ... while the halo on the background stays black
    assert (gapped[~covered].max(-1) < 64).sum() > 100

    # The default draws the (black) halo there instead
    crossing_viewer.set_halo(thickness=3)
    assert np.median(_render(crossing_viewer)[gaps]) < 64


def test_halo_gaps_only(crossing_viewer):
    """With `color=None` the background is left alone."""
    gaps, plain, gapped, covered = _gap_pixels(crossing_viewer, color=None)
    assert gaps.sum() > 100
    # Away from the objects' anti-aliased edges, which blend with a gap
    outside = _erode(~covered, 2)
    assert np.array_equal(gapped[outside], plain[outside])


def test_halo_gaps_follow_the_background(crossing_viewer):
    """Gaps show the background - also one changed after the fact."""
    gaps, _, _, _ = _gap_pixels(crossing_viewer, color=None)
    # The gaps' own edges are anti-aliased against the sphere: leave them out
    gaps = _erode(gaps, 2)
    assert gaps.sum() > 50

    # A gradient, bottom to top: the leftmost column is all background
    crossing_viewer.set_bgcolor("#000", "#fff")
    gapped = _render(crossing_viewer)
    background = gapped[:, 0][:, None, :].repeat(gapped.shape[1], 1)
    assert np.abs(gapped[gaps] - background[gaps]).max() < 4


def test_halo_gaps_environment(crossing_viewer):
    """Over an environment background, gaps take its average color."""
    crossing_viewer.set_environment("sunset", show_background=True)
    crossing_viewer.set_halo(behind="gap")
    colors = crossing_viewer._background_colors()
    # Warm, light - not the plain background color left over underneath
    assert colors.r > colors.b > 0.5


def test_halo_explicit_background(viewer):
    """A background given explicitly must not be replaced by the viewer's."""
    viewer.add_effect("halo", behind="gap", background="#f00")
    assert viewer._halo_pass.background_source is None
    assert viewer._halo_pass.background[0].hex == "#ff0000"


def test_halo_color_none_warns(viewer):
    with pytest.warns(UserWarning, match="draws nothing"):
        viewer.set_halo(color=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        viewer.set_halo(color=None, behind="gap")


def test_halo_gaps_transparent(crossing_viewer):
    """On a transparent screenshot, gaps are holes and add no rim."""

    def alpha():
        image = crossing_viewer.screenshot(filename=None, alpha=True)
        return np.asarray(image)[..., 3]

    plain = alpha()
    covered = plain == 255
    crossing_viewer.set_halo(behind="gap", color=None, thickness=3)
    gapped = alpha()
    assert (gapped[_erode(covered, 2)] < 10).sum() > 100
    # No rim: away from the objects' edges, coverage is as it was
    outside = _erode(~covered, 2)
    assert np.array_equal(gapped[outside], plain[outside])


def test_halo_auto_color(viewer):
    """"auto" must take the color of the object casting the halo."""
    viewer.set_bgcolor("w")
    viewer.add_mesh(tm.creation.icosphere(subdivisions=3, radius=0.8), color="red")
    viewer.set_halo(color="auto", thickness=4)
    assert viewer._halo_pass.color == "auto"
    outside = ~_object_mask(viewer, erode=0)

    def halo_pixels():
        """Dark pixels off the object, i.e. the halo."""
        image = _render(viewer)
        return image[(image.max(axis=-1) < 200) & outside]

    halo = halo_pixels()
    assert len(halo) > 100
    # ... in a dark red rather than in black or grey
    assert np.median(halo[:, 0] - halo[:, 1]) > 30

    viewer.set_halo(color="#000", thickness=4)
    halo = halo_pixels()
    assert np.median(np.abs(halo[:, 0] - halo[:, 1])) < 5


def test_halo_transparent_background(sphere_viewer):
    """On a transparent screenshot the halo must bring its own coverage."""
    covered = (np.asarray(sphere_viewer.screenshot(filename=None))[..., 3] > 0).sum()
    sphere_viewer.set_halo(thickness=4)
    image = np.asarray(sphere_viewer.screenshot(filename=None))
    assert (image[..., 3] > 0).sum() > covered + 100

    # ... and keep its color where it is semi-transparent: a half-transparent
    # white halo is white at half coverage, not grey. N.B. without
    # supersampling: pygfx's downsampling filter squares the alpha channel
    # (see the end of its `ssaa.wgsl`), which is not the halo's doing.
    sphere_viewer.set_halo(color="#fff8", thickness=4)
    image = np.asarray(
        sphere_viewer.screenshot(filename=None, supersample=1, pixel_ratio=1)
    ).astype(int)
    halo = image[(image[..., 3] > 120) & (image[..., 3] < 150)]
    assert len(halo) > 100
    assert np.median(halo[:, :3]) > 245


def test_halo_is_round(viewer):
    """A thick halo around a tiny object must be a disc, not a star."""
    viewer.set_bgcolor("w")
    for pos in ((-1, -1, 0), (1, 1, 0)):  # far apart: each ~1 px on screen
        dot = tm.creation.icosphere(subdivisions=2, radius=0.015)
        dot.apply_translation(pos)
        viewer.add_mesh(dot, color="k")
    viewer.set_view("XY")
    viewer.set_halo(thickness=6, debug=True)
    mask = np.asarray(
        viewer.screenshot(filename=None, alpha=False, pixel_ratio=1, supersample=1)
    )[..., 0] > 128
    # Two discs of radius ~6.5 px cover ~2 * pi * 6.5**2 = ~265 px; the
    # 8-pointed star an axis-and-diagonals search draws covers ~100
    assert mask.sum() > 200


@pytest.mark.parametrize("camera", ["ortho", "perspective"])
def test_halo_cameras(camera):
    """Both camera types must produce halos (they scale differently)."""
    v = oc.Viewer(offscreen=True, size=(200, 200), camera=camera)
    v.add_mesh(tm.creation.icosphere(subdivisions=3), color="w")
    v.set_halo(debug=True)
    assert (_render(v).max(axis=-1) > 128).sum() > 50
    v.close()


def test_halo_errors(viewer):
    with pytest.raises(ValueError, match="thickness"):
        HaloPass(viewer.camera, thickness=0)
    with pytest.raises(ValueError, match="softness"):
        HaloPass(viewer.camera, softness=2)
    with pytest.raises(ValueError, match="depth_threshold"):
        HaloPass(viewer.camera, depth_threshold=0)
    with pytest.raises(ValueError, match="behind"):
        HaloPass(viewer.camera, behind="gaps")
    with pytest.raises(ValueError, match="background"):
        HaloPass(viewer.camera, background=["w", "k", "r"])
    # Thicker than the shader's search radius is capped, with a warning
    with pytest.warns(UserWarning, match="capped"):
        assert HaloPass(viewer.camera, thickness=100).thickness == 16


# --- Hatching ---------------------------------------------------------------


# Patterns are measured in pixels, so these tests want the frame at exactly
# the size it is drawn at
ONE_SAMPLE = dict(pixel_ratio=1, supersample=1)


def _shot1(viewer, alpha=False):
    """A screenshot at one sample per output pixel, as uint8."""
    return np.asarray(viewer.screenshot(filename=None, alpha=alpha, **ONE_SAMPLE))


def _mask1(viewer, erode=2):
    """`_object_mask` at one sample per output pixel, to go with `_shot1`."""
    return _object_mask(viewer, erode=erode, **ONE_SAMPLE)


def _darkness(image):
    """Per-pixel darkness, from 0 (white) to 255 (black)."""
    return 255 - image[..., :3].astype(float).mean(-1)


def _ink(image, mask):
    """Mean darkness (0-1) of the pixels in `mask`."""
    return _darkness(image)[mask].mean() / 255


def _period(profile):
    """The dominant period (in pixels) of a 1D signal."""
    power = np.abs(np.fft.rfft(profile - profile.mean())) ** 2
    k = np.argmax(power[2:]) + 2  # skip the constant and the slowest wave
    return len(profile) / k


def test_set_hatching(sphere_viewer):
    covered = _mask1(sphere_viewer, erode=0)
    mask = _erode(covered, 2)
    before = _shot1(sphere_viewer)
    sphere_viewer.set_hatching()
    assert sphere_viewer._hatching_pass.enabled
    after = _shot1(sphere_viewer)

    # Ink on the object ...
    assert _ink(after, mask) > _ink(before, mask) + 0.02
    # ... and nothing on the background (beyond anti-aliased edge pixels)
    outside = _erode(~covered, 2)
    assert np.array_equal(after[outside], before[outside])

    sphere_viewer.set_hatching(False)
    assert not sphere_viewer._hatching_pass.enabled
    assert np.array_equal(_shot1(sphere_viewer), before)


def test_hatching_keeps_alpha(sphere_viewer):
    """On a transparent screenshot, coverage must not change."""
    before = _shot1(sphere_viewer, alpha=True)[..., 3]
    sphere_viewer.set_hatching(fill="white")
    after = _shot1(sphere_viewer, alpha=True)[..., 3]
    assert np.array_equal(before, after)


@pytest.mark.parametrize("style", ["lines", "dots"])
def test_hatching_density(sphere_viewer, style):
    """More density, more ink; none at all for a density of 0."""
    mask = _mask1(sphere_viewer)
    before = _shot1(sphere_viewer)
    ink = []
    for density in (0, 1, 2):
        sphere_viewer.set_hatching(style=style, density=density)
        ink.append(_ink(_shot1(sphere_viewer), mask))
    assert ink[0] == pytest.approx(_ink(before, mask), abs=1e-3)
    assert ink[0] < ink[1] - 0.02 < ink[2] - 0.04


def test_hatching_styles_differ(sphere_viewer):
    sphere_viewer.set_hatching(style="lines")
    lines = _shot1(sphere_viewer)
    sphere_viewer.set_hatching(style="dots")
    dots = _shot1(sphere_viewer)
    assert np.abs(lines.astype(int) - dots.astype(int)).mean() > 1


@pytest.mark.parametrize("spacing", [6, 10])
def test_hatching_spacing(sphere_viewer, spacing):
    """Vertical lines must repeat every `spacing` pixels across the image."""
    mask = _mask1(sphere_viewer)
    sphere_viewer.set_hatching(spacing=spacing, angle=90, fill="white", density=2)
    ink = _darkness(_shot1(sphere_viewer))
    rows, cols = np.nonzero(mask)
    # The middle of the sphere, where every column is on the object
    r0, r1 = np.percentile(rows, [35, 65]).astype(int)
    c0, c1 = np.percentile(cols, [10, 90]).astype(int)
    assert _period(ink[r0:r1, c0:c1].mean(0)) == pytest.approx(spacing, abs=0.6)


def test_hatching_angle(viewer):
    """Horizontal lines vary from row to row, not from column to column."""
    # A flat face seen head-on, lit evenly by the fixed light: one set of
    # lines of the same width everywhere, no cross-hatching
    viewer.set_bgcolor("w")
    viewer.add_mesh(tm.creation.box((2, 2, 0.1)), color="w")
    viewer.set_view("XY")
    rows, cols = np.nonzero(_mask1(viewer, erode=4))

    def strength(angle, axis):
        viewer.set_hatching(angle=angle, tone="light", density=2, fill="white")
        ink = _darkness(_shot1(viewer))
        patch = ink[rows.min() : rows.max(), cols.min() : cols.max()]
        assert patch.mean() > 20  # there are lines at all
        return patch.mean(axis).std()

    # axis=1: averaged along each row, i.e. a profile down the rows. Lines
    # along the rows make it go up and down; across them it is flat.
    assert strength(0, axis=1) > 10 * strength(0, axis=0)
    assert strength(90, axis=0) > 10 * strength(90, axis=1)


def test_hatching_tone(sphere_viewer):
    """"light" ignores the objects' colors; "image" does not."""
    mask = _mask1(sphere_viewer)
    sphere = sphere_viewer.objects[list(sphere_viewer.objects)[0]][0]

    def shot(color, tone):
        sphere.material.color = color
        sphere_viewer.set_hatching(tone=tone, fill="white")
        return _shot1(sphere_viewer)

    pale, dark = shot("#ffbb78", "light"), shot("#1f3b73", "light")
    assert np.abs(pale.astype(int) - dark.astype(int))[mask].mean() < 1
    pale, dark = shot("#ffbb78", "image"), shot("#1f3b73", "image")
    assert _ink(dark, mask) > _ink(pale, mask) + 0.1


def test_hatching_fill(sphere_viewer):
    mask = _mask1(sphere_viewer)

    sphere_viewer.set_hatching()
    obj = _shot1(sphere_viewer)[mask].astype(int)
    assert np.median(obj[:, 0] - obj[:, 2]) > 30  # still orange

    sphere_viewer.set_hatching(fill="white")
    obj = _shot1(sphere_viewer)[mask].astype(int)
    assert np.abs(obj[:, 0] - obj[:, 2]).max() < 3  # ink on white: grey
    assert obj.max() > 250  # where there is no ink, it is white


@pytest.mark.parametrize("camera", ["ortho", "perspective"])
def test_hatching_cameras(camera):
    """Both camera types must hatch from the surface orientation.

    (`tone="image"` does not use the camera at all.)
    """
    v = oc.Viewer(offscreen=True, size=(200, 200), camera=camera)
    v.set_bgcolor("w")
    v.add_mesh(tm.creation.icosphere(subdivisions=3), color="w")
    v.set_hatching(tone="light", fill="white", density=1.5)
    image = _shot1(v)[..., :3]
    assert (image.max(-1) < 64).sum() > 100
    v.close()


def test_hatching_errors(viewer):
    with pytest.raises(ValueError, match="style"):
        HatchingPass(viewer.camera, style="waves")
    with pytest.raises(ValueError, match="tone"):
        HatchingPass(viewer.camera, tone="dark")
    with pytest.raises(ValueError, match="spacing"):
        HatchingPass(viewer.camera, spacing=1)
    with pytest.raises(ValueError, match="density"):
        HatchingPass(viewer.camera, density=-1)


# --- Matcap -----------------------------------------------------------------


@pytest.mark.parametrize("preset", list(MATCAP_PRESETS))
def test_make_matcap(preset):
    image = make_matcap(preset, size=64)
    assert image.shape == (64, 64, 4)
    assert np.isfinite(image).all() and (image >= 0).all()
    # The sphere is lit from above, so its top must be brighter than its
    # bottom (the disc spans the whole image; row 0 is the top)
    assert image[8, 32, :3].mean() > image[56, 32, :3].mean()


def test_make_matcap_overrides():
    plain = make_matcap("pearl", size=32)
    tinted = make_matcap("pearl", size=32, base_color="#f00")
    assert tinted[16, 16, 0] > tinted[16, 16, 1]
    assert not np.allclose(plain, tinted)

    # Relighting it with another environment must change it too
    assert not np.allclose(plain, make_matcap("pearl", size=32, environment="neon"))


def test_matcap_texture_from_image():
    """An off-the-shelf matcap PNG (uint8 sRGB) must be usable directly."""
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[:, :, 0] = 255
    tex_map = matcap_texture(image)
    assert isinstance(tex_map, gfx.TextureMap)
    assert tex_map.texture.size[:2] == (16, 16)

    with pytest.raises(ValueError, match="matcap image"):
        matcap_texture(np.zeros((16, 16)))


def test_matcap_errors():
    with pytest.raises(ValueError, match="Unknown matcap preset"):
        make_matcap("nope")
    with pytest.raises(ValueError, match="Unknown matcap propert"):
        make_matcap("pearl", bogus=1)
    with pytest.raises(ValueError, match="tint"):
        MatcapMeshMaterial(tint=2)


def test_set_matcap(scene_viewer):
    before = _render(scene_viewer)
    scene_viewer.set_matcap("clay")

    material = scene_viewer.objects["sphere"][0].material
    assert isinstance(material, MatcapMeshMaterial)
    assert material.matcap.preset == "clay"
    assert material.tint == pytest.approx(MATCAP_PRESETS["clay"]["tint"])
    assert not np.allclose(before, _render(scene_viewer))

    # Switching it off restores the original material
    scene_viewer.set_matcap(None)
    assert isinstance(scene_viewer.objects["sphere"][0].material, gfx.MeshPhongMaterial)
    assert np.allclose(before, _render(scene_viewer))


def test_set_matcap_subset(scene_viewer):
    scene_viewer.set_matcap("jade", objects="sphere")
    assert isinstance(scene_viewer.objects["sphere"][0].material, MatcapMeshMaterial)
    assert not isinstance(scene_viewer.objects["box"][0].material, MatcapMeshMaterial)


def test_set_matcap_tint(scene_viewer):
    """Tinting must let an object's own color through."""
    scene_viewer.set_matcap("pearl", tint=1.0)
    tinted = _render(scene_viewer)
    scene_viewer.set_matcap("pearl", tint=0.0)
    plain = _render(scene_viewer)
    # The meshes are bluish, so tinting has to cost them red
    lit = plain.max(axis=-1) > 20
    assert tinted[lit][:, 0].mean() < plain[lit][:, 0].mean()


def test_matcap_ignores_lights(scene_viewer):
    """A matcap is shaded by its image alone."""
    scene_viewer.set_matcap("pearl", tint=0)
    before = _render(scene_viewer)
    scene_viewer.headlight = not scene_viewer.headlight
    assert np.allclose(before, _render(scene_viewer))


def test_add_mesh_matcap(viewer):
    viewer.add_mesh(tm.creation.icosphere(), color="w", matcap="gold", name="m")
    material = viewer.objects["m"][0].material
    assert isinstance(material, MatcapMeshMaterial)
    assert material.tint == pytest.approx(MATCAP_PRESETS["gold"]["tint"])

    with pytest.raises(ValueError, match="cannot be combined"):
        viewer.add_mesh(tm.creation.icosphere(), matcap="gold", silhouette=2)
    with pytest.raises(ValueError, match="cannot be combined"):
        viewer.add_mesh(tm.creation.icosphere(), matcap="gold", shader="toon")


def test_set_matcap_skips_environment(scene_viewer):
    """A matcap mesh must keep its material when an environment is set."""
    scene_viewer.set_matcap("clay", objects="sphere")
    scene_viewer.set_environment("studio")
    assert isinstance(scene_viewer.objects["sphere"][0].material, MatcapMeshMaterial)
    assert isinstance(scene_viewer.objects["box"][0].material, gfx.MeshStandardMaterial)


# --- Cel shading ------------------------------------------------------------


def _radius(size):
    t = (np.arange(size) + 0.5) / size * 2 - 1
    x, y = np.meshgrid(t, -t)
    return np.sqrt(x * x + y * y)


def _tones(image, tolerance=3):
    """The distinct flat tones of a matcap, brightest first.

    The quantization runs on the luminance (so that hues survive), which is
    therefore also where the tones come out flat.
    """
    inside = _radius(image.shape[0]) <= 0.95  # the rim is transitions, not tones
    luminance = image[inside] @ [0.2126, 0.7152, 0.0722]
    values, counts = np.unique(np.round(luminance, tolerance), return_counts=True)
    # Only tones that cover real area: a hard terminator still leaves a
    # handful of pixels part-way between two bands
    return sorted(values[counts > 0.02 * inside.sum()].tolist(), reverse=True)


def _cel(**overrides):
    """A cel-shaded recipe on a neutral rig, so the tones come out grey.

    The sky is nearly black and the key light bright, so that the shading
    spans the full range and every band gets some of the sphere.
    """
    recipe = dict(
        environment=dict(
            sky="#141414", horizon="#141414", ground="#141414", gradient=1.0,
            lights=(dict(direction=(-0.4, 0.6, 0.7), color="#ffffff",
                         intensity=7.0, angle=30, softness=0.5),),
        ),
        base_color="#ffffff", specular=0.0, rim=0.0, band_softness=0.0,
        tint=1.0,
    )
    recipe.update(overrides)
    return recipe


@pytest.mark.parametrize("bands", [2, 3, 5])
def test_bands_quantize_the_shading(bands):
    """`bands` must produce exactly that many flat tones."""
    assert len(_tones(make_matcap(_cel(bands=bands), size=128)[..., :3])) == bands


def test_bands_keep_the_surface_color():
    """The top tone must be the base color, not white."""
    image = make_matcap(_cel(bands=3, base_color="#808080"), size=64)[..., :3]
    # #808080 is 0.2159 in linear light; the shading itself tops out at 1
    assert max(_tones(image)) == pytest.approx(0.2159, abs=1e-3)


def test_band_softness_blurs_the_terminator():
    """Softening the steps must take the flat tones away again."""
    hard = make_matcap(_cel(bands=3), size=96)[..., :3]
    soft = make_matcap(_cel(bands=3, band_softness=1.0), size=96)[..., :3]
    assert len(_tones(hard)) == 3
    # Only the clamped top band survives; the terminators below it are gone
    assert _tones(soft) == [pytest.approx(1.0)]


def test_edge_darkens_the_silhouette():
    plain = make_matcap("pearl", size=96)[..., :3]
    inked = make_matcap("pearl", size=96, edge=0.9, edge_width=0.06)[..., :3]
    radius = _radius(96)
    rim = radius > 0.99
    # `edge` = 0.9 leaves a tenth of the color at the very edge ...
    assert inked[rim].mean() < 0.2 * plain[rim].mean()
    # ... and nothing at all is touched further in than `edge_width`
    assert np.allclose(inked[radius < 0.93], plain[radius < 0.93])


def test_cel_shading_errors():
    with pytest.raises(ValueError, match="bands must be"):
        make_matcap("pearl", bands=1)
    with pytest.raises(ValueError, match="edge_width"):
        make_matcap("pearl", edge=0.5, edge_width=0)


@pytest.mark.parametrize("preset", ["toon", "toon_light"])
def test_blender_toon_presets(preset):
    """Both cel-shaded presets must land on three clearly separated tones."""
    recipe = dict(MATCAP_PRESETS[preset], specular=0.0, rim=0.0, edge=0.0)
    tones = _tones(make_matcap(recipe, size=128)[..., :3])
    assert len(tones) == 3
    assert tones[0] > tones[1] > tones[2]


def test_set_matcap_cel_shading(scene_viewer):
    """Cel shading must be reachable as an override on any preset."""
    scene_viewer.set_matcap("jade")
    smooth = _render(scene_viewer)
    scene_viewer.set_matcap("jade", bands=3, band_softness=0.0, edge=0.8)
    assert not np.allclose(smooth, _render(scene_viewer))


# --- Temporal accumulation --------------------------------------------------


def test_jitter_sequence():
    from octarine.shaders.accumulate import jitter

    assert jitter(0, 16) == (0.0, 0.0)  # the first frame is an ordinary one
    shifts = [jitter(i, 16) for i in range(1, 16)]
    assert all(-0.5 <= x < 0.5 and -0.5 <= y < 0.5 for x, y in shifts)
    assert len(set(shifts)) == 15  # all different ...
    assert jitter(16, 16) == jitter(1, 16)  # ... and then round again
    assert jitter(5, 1) == (0.0, 0.0)  # one frame: nothing to average a shift


def _thin_scene(**kwargs):
    """Thin rods at an angle: detail narrower than a pixel."""
    v = oc.Viewer(offscreen=True, size=(100, 100), shadows=False, **kwargs)
    v.set_bgcolor("w")
    for i in range(5):
        rod = tm.creation.cylinder(radius=0.004, height=2)
        # Cylinders run along z, i.e. towards the camera: lay them flat
        rod.apply_transform(tm.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        rod.apply_transform(tm.transformations.rotation_matrix(0.3 + 0.2 * i, [0, 0, 1]))
        rod.apply_translation([0.15 * i, 0, 0])
        v.add_mesh(rod, color="k")
    v.set_view("XY")
    v.renderer.pixel_ratio = 1
    return v


def _frame(v):
    v.canvas.draw()  # one pass through the render loop
    return np.asarray(v.renderer.snapshot())[..., :3].astype(float)


def test_accumulation_smooths_thin_detail():
    """Averaged frames must come out close to a supersampled screenshot."""
    v = _thin_scene()
    reference = np.asarray(
        v.screenshot(filename=None, pixel_ratio=1, supersample=4, alpha=False)
    )[..., :3].astype(float)
    plain = _frame(v)
    v.set_accumulation(frames=8)
    for _ in range(8):
        accumulated = _frame(v)
    assert v._accum_pass.converged
    near = reference.min(-1) < 250
    error = lambda image: np.abs(image - reference)[near].mean()  # noqa: E731
    assert error(accumulated) < 0.6 * error(plain)
    # The shifts are for the render only: the camera itself is never touched
    assert v.camera._view_offset is None
    v.close()


def test_accumulation_restarts(sphere_viewer):
    """Anything that changes the picture must start the average over."""
    v = sphere_viewer
    v.set_accumulation(frames=4)
    accum = v._accum_pass
    for _ in range(6):
        _frame(v)
    assert accum.converged and accum.count == 4

    v.camera.local.position = v.camera.local.position + np.array([0.01, 0, 0])
    _frame(v)
    assert accum.count == 1
    for _ in range(4):
        _frame(v)
    v.set_colors("red")
    _frame(v)
    assert accum.count == 1


def test_accumulation_reactive_settles(sphere_viewer):
    """In reactive mode: draw until the average has settled, then sleep."""
    v = sphere_viewer
    v.render_trigger = "reactive"
    v.set_accumulation(frames=8)
    requests = []
    v.canvas.request_draw = lambda *args: requests.append(1)

    def frames_until_idle(limit=50):
        n = 0
        while requests and n < limit:
            requests.clear()
            v.canvas.draw()
            n += 1
        return n

    requests.append(1)
    assert frames_until_idle() == 8
    assert frames_until_idle() == 0  # nothing changed: nothing drawn
    v.set_colors("blue")
    assert frames_until_idle() == 8


def test_accumulation_leaves_screenshots_alone(sphere_viewer):
    v = sphere_viewer

    def shot():
        return np.asarray(v.screenshot(filename=None, pixel_ratio=1, alpha=False))

    before = shot()
    v.set_accumulation()
    for _ in range(5):
        _frame(v)
    assert np.array_equal(shot(), before)
    # ... and the average simply goes on afterwards
    _frame(v)
    assert v._accumulating() is not None and v._accum_pass.count >= 1


def test_accumulation_keeps_view_offset(sphere_viewer):
    """A view offset set on the camera must survive, shifted only per frame."""
    v = sphere_viewer
    v.set_accumulation(frames=4)
    v.camera.set_view_offset(400, 400, 100, 50, 200, 200)
    seen = []
    draw = v._draw_scene

    def spy():
        vo = v.camera._view_offset
        seen.append((vo["x"], vo["y"], vo["width"]))
        draw()

    v._draw_scene = spy
    for _ in range(3):
        _frame(v)
    assert seen[0] == (100, 50, 200)  # the first frame is not shifted ...
    for x, y, w in seen[1:]:  # ... the others by less than a pixel
        assert (x, y) != (100, 50) and abs(x - 100) < 1 and abs(y - 50) < 1
        assert w == 200
    vo = v.camera._view_offset  # ... and the offset is back after each frame
    assert (vo["x"], vo["y"], vo["width"]) == (100, 50, 200)


def test_accumulation_holds_autofocus(sphere_viewer):
    """Shifted frames must not move a CPU-driven autofocus."""
    v = sphere_viewer
    v.set_depth_of_field(smooth=0.5)
    v.set_accumulation(frames=4)
    held = []
    dof = v._dof_pass
    step = dof._autofocus_step
    dof._autofocus_step = lambda depth: (held.append(1), step(depth))
    for _ in range(4):
        _frame(v)
    assert len(held) == 1  # only the first, unshifted frame looks
    assert not dof.hold_focus  # ... and nothing is held between frames


def test_accumulation_errors(viewer):
    from octarine.shaders import AccumulationPass

    with pytest.raises(ValueError, match="frames"):
        AccumulationPass(frames=0)
    viewer.set_accumulation(frames=8)
    viewer.set_accumulation(False)
    assert not viewer._accum_pass.enabled


def test_gui_follows_accumulation(controls, scene_viewer):
    v, c = scene_viewer, controls
    v.set_accumulation(frames=32)
    assert c.accum_checkbox.isChecked()
    assert slider_value(c.accum_frames_slider) == 32
    c.accum_frames_slider.setValue(slider_ticks(c.accum_frames_slider, 8))
    assert v._accum_pass.frames == 8
    c.accum_checkbox.setChecked(False)
    assert not v._accum_pass.enabled
    v.set_accumulation(frames=12)
    assert c.accum_checkbox.isChecked()
    assert slider_value(c.accum_frames_slider) == 12


# --- Effect ordering --------------------------------------------------------


def test_effect_pass_order(viewer):
    """Passes must run in their fixed order, whatever order they are added in."""
    viewer.set_tonemapping("aces")
    viewer.set_depth_of_field(focus=5)
    viewer.set_outline()
    viewer.set_halo()
    viewer.set_ambient_occlusion()
    viewer.set_hatching()
    viewer.set_accumulation()

    names = [type(p).__name__ for p in viewer.renderer.effect_passes]
    order = [
        "AmbientOcclusionPass",
        "HatchingPass",
        "HaloPass",
        "OutlinePass",
        "DepthOfFieldPass",
        "ToneMappingPass",
        "AccumulationPass",
    ]
    assert [n for n in names if n in order] == order
    # pygfx' anti-aliasing wants the tone mapped image, so it goes last
    assert names[-1].endswith("AAPass")


def test_add_effect_route(viewer):
    """The new passes are also reachable through `add_effect`."""
    viewer.add_effect("outline", thickness=3)
    viewer.add_effect("tonemap", mode="reinhard", exposure=1.5)
    assert viewer._outline_pass.thickness == 3
    assert viewer._tonemap_pass.mode == "reinhard"
    assert viewer._tonemap_pass.exposure == pytest.approx(1.5)

    # ... and updating an existing one goes to the same pass
    viewer.add_effect("outline", thickness=1)
    assert viewer._outline_pass.thickness == 1
    assert sum(isinstance(p, OutlinePass) for p in viewer.renderer.effect_passes) == 1

    viewer.add_effect("outline", disable=True)
    assert viewer._outline_pass is None
    viewer.add_effect("tonemap", disable=True)
    assert viewer._tonemap_pass is None

    viewer.add_effect("halo", thickness=3, color="auto", behind="gap")
    assert viewer._halo_pass.thickness == 3
    assert viewer._halo_pass.color == "auto"
    assert viewer._halo_pass.behind == "gap"
    # Also a pass made this way is told about the background
    assert viewer._halo_pass.background_source is not None
    viewer.add_effect("halo", disable=True)
    assert viewer._halo_pass is None

    viewer.add_effect("hatching", style="dots", spacing=8)
    assert viewer._hatching_pass.style == "dots"
    assert viewer._hatching_pass.spacing == 8
    viewer.add_effect("hatching", disable=True)
    assert viewer._hatching_pass is None


# --- GUI --------------------------------------------------------------------


@pytest.fixture()
def controls(scene_viewer):
    # Note that the import can also fail if PySide6 *is* installed but clashes
    # with another Qt binding in the same environment - skip either way
    QtWidgets = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    from octarine.controls import Controls

    return Controls(scene_viewer)


def test_environment_gui(controls, scene_viewer):
    assert not controls.env_checkbox.isChecked()

    controls.env_checkbox.setChecked(True)
    assert scene_viewer.environment is not None

    presets = list(ENVIRONMENT_PRESETS)
    controls.env_dropdown.setCurrentIndex(presets.index("sky"))
    assert scene_viewer.environment.preset == "sky"

    controls.env_background_checkbox.setChecked(True)
    assert isinstance(scene_viewer._background.material, gfx.BackgroundSkyboxMaterial)

    controls.env_checkbox.setChecked(False)
    assert scene_viewer.environment is None


def test_outline_gui(controls, scene_viewer):
    controls.outline_checkbox.setChecked(True)
    assert scene_viewer._outline_pass.enabled

    controls.outline_thickness_slider.setValue(3)
    assert scene_viewer._outline_pass.thickness == 3

    controls.outline_color_dropdown.setCurrentIndex(1)  # white
    assert scene_viewer._outline_pass.color.hex.lower() == "#ffffff"

    controls.outline_checkbox.setChecked(False)
    assert not scene_viewer._outline_pass.enabled


def test_halo_gui(controls, scene_viewer):
    controls.halo_checkbox.setChecked(True)
    assert scene_viewer._halo_pass.enabled
    assert controls.halo_opacity_slider.isEnabled()

    slider = controls.halo_thickness_slider
    slider.setValue(round(4 / slider._step))
    assert scene_viewer._halo_pass.thickness == 4

    slider = controls.halo_softness_slider
    slider.setValue(round(0.5 / slider._step))
    assert scene_viewer._halo_pass.softness == pytest.approx(0.5)

    controls.halo_behind_dropdown.setCurrentIndex(1)
    assert scene_viewer._halo_pass.behind == "gap"

    controls.halo_color_dropdown.setCurrentIndex(1)  # white
    assert scene_viewer._halo_pass.color.hex.lower() == "#ffffff"

    # "auto" has no opacity of its own
    controls.halo_color_dropdown.setCurrentIndex(3)
    assert scene_viewer._halo_pass.color == "auto"
    assert not controls.halo_opacity_slider.isEnabled()

    # ... nor has "None"
    controls.halo_color_dropdown.setCurrentIndex(4)
    assert scene_viewer._halo_pass.color is None
    assert not controls.halo_opacity_slider.isEnabled()

    controls.halo_checkbox.setChecked(False)
    assert not scene_viewer._halo_pass.enabled


def test_halo_gui_keeps_api_settings(scene_viewer):
    """Settings the panel cannot show must survive changes made in it."""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    from octarine.controls import Controls

    scene_viewer.set_halo(color="red", thickness=12, depth_threshold=0.1)
    controls = Controls(scene_viewer)
    assert controls.halo_color_dropdown.currentText() == "Custom"

    controls.halo_behind_dropdown.setCurrentIndex(2)
    halo = scene_viewer._halo_pass
    assert halo.behind == "none"
    assert halo.color.hex == "#ff0000"
    assert halo.thickness == pytest.approx(12)
    assert halo.depth_threshold == pytest.approx(0.1)


def test_hatching_gui(controls, scene_viewer):
    controls.hatching_checkbox.setChecked(True)
    hatching = scene_viewer._hatching_pass
    assert hatching.enabled
    assert controls.hatching_angle_slider.isEnabled()

    slider = controls.hatching_spacing_slider
    slider.setValue(round(10 / slider._step))
    assert hatching.spacing == 10

    slider = controls.hatching_angle_slider
    slider.setValue(round(30 / slider._step))
    assert hatching.angle == 30

    slider = controls.hatching_density_slider
    slider.setValue(round(1.5 / slider._step))
    assert hatching.density == pytest.approx(1.5)

    slider = controls.hatching_opacity_slider
    slider.setValue(round(0.5 / slider._step))
    assert hatching.color.a == pytest.approx(0.5)

    controls.hatching_tone_dropdown.setCurrentIndex(1)
    assert hatching.tone == "light"

    controls.hatching_fill_dropdown.setCurrentIndex(1)  # white
    assert hatching.fill.hex == "#ffffff"

    # Dots have no direction
    controls.hatching_style_dropdown.setCurrentIndex(1)
    assert hatching.style == "dots"
    assert not controls.hatching_angle_slider.isEnabled()

    controls.hatching_checkbox.setChecked(False)
    assert not hatching.enabled


def test_hatching_gui_keeps_api_settings(scene_viewer):
    """Settings the panel cannot show must survive changes made in it."""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    from octarine.controls import Controls

    scene_viewer.set_hatching(color="navy", fill="#fff8e7", spacing=40, density=4)
    controls = Controls(scene_viewer)
    assert controls.hatching_fill_dropdown.currentText() == "Custom"

    controls.hatching_tone_dropdown.setCurrentIndex(1)
    hatching = scene_viewer._hatching_pass
    assert hatching.tone == "light"
    assert hatching.color.hex == gfx.Color("navy").hex
    assert hatching.fill.hex == "#fff8e7"
    assert hatching.spacing == pytest.approx(40)
    assert hatching.density == pytest.approx(4)


def test_hatching_gui_restores_switched_off_settings(scene_viewer):
    """Ticking the checkbox must bring back what was set before."""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    from octarine.controls import Controls

    scene_viewer.set_hatching(style="dots", spacing=12.3, angle=47, fill="#fff8")
    scene_viewer.set_hatching(False)
    controls = Controls(scene_viewer)
    assert not controls.hatching_checkbox.isChecked()
    # A see-through white is not the "White" entry
    assert controls.hatching_fill_dropdown.currentText() == "Custom"

    controls.hatching_checkbox.setChecked(True)
    hatching = scene_viewer._hatching_pass
    assert hatching.style == "dots"
    assert hatching.spacing == pytest.approx(12.3)
    assert hatching.angle == 47
    assert hatching.fill.hexa == "#ffffff88"


def test_set_hatching_bad_value_changes_nothing(viewer):
    viewer.set_hatching(style="lines", color="#000")
    with pytest.raises(ValueError, match="spacing"):
        viewer.set_hatching(style="dots", color="red", spacing=1)
    assert viewer._hatching_pass.style == "lines"
    assert viewer._hatching_pass.color.hex == "#000000"


def test_matcap_gui(controls, scene_viewer):
    controls.matcap_checkbox.setChecked(True)
    assert isinstance(scene_viewer.objects["sphere"][0].material, MatcapMeshMaterial)

    presets = list(MATCAP_PRESETS)
    controls.matcap_dropdown.setCurrentIndex(presets.index("metal"))
    assert scene_viewer.objects["sphere"][0].material.matcap.preset == "metal"

    controls.matcap_checkbox.setChecked(False)
    assert isinstance(scene_viewer.objects["sphere"][0].material, gfx.MeshPhongMaterial)


def test_tonemap_gui(controls, scene_viewer):
    controls.tonemap_checkbox.setChecked(True)
    assert scene_viewer._tonemap_pass.mode == "aces"

    modes = list(TONEMAP_MODES)
    controls.tonemap_dropdown.setCurrentIndex(modes.index("filmic"))
    assert scene_viewer._tonemap_pass.mode == "filmic"

    slider = controls.tonemap_exposure_slider
    slider.setValue(round(1.0 / slider._step))  # +1 stop
    assert scene_viewer._tonemap_pass.exposure == pytest.approx(2.0)

    controls.tonemap_checkbox.setChecked(False)
    assert scene_viewer._tonemap_pass is None


def test_gui_follows_outline(controls, scene_viewer):
    """Effects changed via the API must show up in an open panel - and
    survive touching one of its other controls. (Likewise below.)"""
    v, c = scene_viewer, controls
    assert v.controls is c
    # A color the dropdown does not have, and a threshold
    v.set_outline(color="#ff000080", thickness=3, depth_threshold=0.05)
    assert c.outline_checkbox.isChecked()
    assert c.outline_color_dropdown.currentText() == "Custom"
    assert slider_value(c.outline_thickness_slider) == 3
    c.outline_normal_slider.setValue(slider_ticks(c.outline_normal_slider, 0.5))
    p = v._outline_pass
    assert p.normal_threshold == pytest.approx(0.5)
    assert p.color.hex == "#ff0000" and p.color.a == pytest.approx(0.5, abs=0.01)
    assert p.thickness == 3 and p.depth_threshold == pytest.approx(0.05)
    v.set_outline(False)
    assert not c.outline_checkbox.isChecked()


def test_gui_follows_halo(controls, scene_viewer):
    v, c = scene_viewer, controls
    v.set_halo(color="auto", thickness=5, behind="gap")
    assert c.halo_checkbox.isChecked()
    assert c.halo_color_dropdown.currentText() == "Object color"
    assert c.halo_behind_dropdown.currentText() == "Gap"
    assert slider_value(c.halo_thickness_slider) == 5
    c.halo_softness_slider.setValue(slider_ticks(c.halo_softness_slider, 0.5))
    p = v._halo_pass
    assert p.softness == pytest.approx(0.5)
    assert (p.color, p.behind, p.thickness) == ("auto", "gap", 5)


def test_gui_follows_hatching(controls, scene_viewer):
    v, c = scene_viewer, controls
    # The ink color has no control at all
    v.set_hatching(style="dots", spacing=9, color="navy")
    assert c.hatching_style_dropdown.currentText() == "Dots"
    assert slider_value(c.hatching_spacing_slider) == pytest.approx(9)
    c.hatching_density_slider.setValue(slider_ticks(c.hatching_density_slider, 2))
    p = v._hatching_pass
    assert p.density == pytest.approx(2)
    assert p.style == "dots" and p.spacing == pytest.approx(9)
    assert p.color.hex == gfx.Color("navy").hex


def test_gui_follows_edl(controls, scene_viewer):
    v, c = scene_viewer, controls
    v.add_effect("edl", strength=12, radius=3)
    assert c.edl_checkbox.isChecked()
    assert slider_value(c.edl_strength_slider) == pytest.approx(12)
    c.edl_radius_slider.setValue(slider_ticks(c.edl_radius_slider, 2))
    assert v._edl_pass.radius == pytest.approx(2)
    assert v._edl_pass.strength == pytest.approx(12)
    v.add_effect("edl", disable=True)
    assert v._edl_pass is None
    assert not c.edl_checkbox.isChecked()


def test_gui_follows_tonemapping(controls, scene_viewer):
    v, c = scene_viewer, controls
    v.set_tonemapping("filmic", exposure=4.0, white_point=6)
    assert c.tonemap_dropdown.currentText() == "Filmic"
    assert slider_value(c.tonemap_exposure_slider) == pytest.approx(2)  # stops
    c.tonemap_white_slider.setValue(slider_ticks(c.tonemap_white_slider, 8))
    p = v._tonemap_pass
    assert p.white_point == pytest.approx(8)
    assert p.mode == "filmic" and p.exposure == pytest.approx(4)
    # ... also via the `exposure` property, which bypasses `set_tonemapping`
    v.exposure = 2.0
    assert slider_value(c.tonemap_exposure_slider) == pytest.approx(1)
    v.set_tonemapping(None)
    assert not c.tonemap_checkbox.isChecked()


def test_gui_follows_environment(controls, scene_viewer):
    v, c = scene_viewer, controls
    # `reflectivity` has no control
    v.set_environment("sky", rotation=90, reflectivity=0.8)
    assert c.env_checkbox.isChecked()
    assert c.env_dropdown.currentText() == "Sky"
    assert slider_value(c.env_rotation_slider) == 90
    c.env_roughness_slider.setValue(slider_ticks(c.env_roughness_slider, 0.7))
    kwargs = v._env_kwargs
    assert kwargs["roughness"] == pytest.approx(0.7)
    assert kwargs["reflectivity"] == 0.8 and kwargs["rotation"] == 90
    v.set_environment(None)
    assert not c.env_checkbox.isChecked()


def test_gui_follows_depth_of_field(controls, scene_viewer):
    v, c = scene_viewer, controls
    # A fixed focus, which toggling "Smooth" must keep
    v.set_depth_of_field(focus=5, aperture=50, max_radius=10)
    assert c.dof_checkbox.isChecked()
    assert c.dof_focus_dropdown.currentText() == "Fix"
    assert slider_value(c.dof_strength_slider) == 50
    c.dof_radius_slider.setValue(slider_ticks(c.dof_radius_slider, 20))
    c.dof_smooth_checkbox.setChecked(True)
    p = v._dof_pass
    assert p.max_radius == 20 and p.aperture == 50 and p.focus == 5

    # A smoothing time of its own survives an off/on cycle in the panel
    v.set_depth_of_field(smooth=1.5)
    v.set_depth_of_field(False)
    assert not c.dof_checkbox.isChecked()
    c.dof_checkbox.setChecked(True)
    assert v._dof_pass.smooth == pytest.approx(1.5)


def test_gui_follows_materials_and_shadows(controls, scene_viewer):
    v, c = scene_viewer, controls
    v.set_silhouette(3)
    assert c.silhouette_checkbox.isChecked()
    assert slider_value(c.silhouette_slider) == pytest.approx(3)
    v.set_silhouette(0)
    assert not c.silhouette_checkbox.isChecked()
    v.set_matcap("gold", tint=0.3)
    assert c.matcap_checkbox.isChecked()
    assert c.matcap_dropdown.currentText() == "Gold"
    assert slider_value(c.matcap_tint_slider) == pytest.approx(0.3)
    v.shadows = not v.shadows
    assert c.shadows_checkbox.isChecked() == v.shadows


def test_gui_section_names(controls):
    """Every name the viewer syncs by must be a section of the panel."""
    import inspect
    import re

    from octarine import viewer

    source = inspect.getsource(viewer)
    sent = set(re.findall(r'syncs_controls\("(\w+)"\)', source))
    sent |= set(viewer.EFFECT_ATTRS)  # via `add_effect`
    sent |= set(re.findall(r'_sync_controls\("(\w+)"\)', source))
    assert sent == set(controls._effect_syncs)


def test_gui_reflects_api_state(scene_viewer):
    """A panel built while the effects are on must reflect them."""
    QtWidgets = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    from octarine.controls import Controls

    scene_viewer.set_environment("neon")
    scene_viewer.set_outline(thickness=2)
    scene_viewer.set_halo(color="auto", thickness=3, softness=0.5)
    scene_viewer.set_hatching(style="dots", tone="light", spacing=8)
    scene_viewer.set_matcap("gold")
    scene_viewer.set_tonemapping("filmic", exposure=2.0)

    controls = Controls(scene_viewer)
    assert controls.env_checkbox.isChecked()
    assert controls.env_dropdown.currentText() == "Neon"
    assert controls.outline_checkbox.isChecked()
    assert controls.outline_thickness_slider.value() == 2
    assert controls.halo_checkbox.isChecked()
    assert controls.halo_color_dropdown.currentText() == "Object color"
    slider = controls.halo_thickness_slider
    assert slider.value() * slider._step == pytest.approx(3)
    assert controls.halo_softness_slider.value() * controls.halo_softness_slider._step == (
        pytest.approx(0.5)
    )
    assert controls.hatching_checkbox.isChecked()
    assert controls.hatching_style_dropdown.currentText() == "Dots"
    assert controls.hatching_tone_dropdown.currentText() == "Fixed light"
    assert controls.hatching_fill_dropdown.currentText() == "Object colors"
    slider = controls.hatching_spacing_slider
    assert slider.value() * slider._step == pytest.approx(8)
    assert not controls.hatching_angle_slider.isEnabled()
    assert controls.matcap_checkbox.isChecked()
    assert controls.matcap_dropdown.currentText() == "Gold"
    assert controls.tonemap_checkbox.isChecked()
    assert controls.tonemap_dropdown.currentText() == "Filmic"
    assert controls.tonemap_exposure_slider.value() == pytest.approx(
        1.0 / controls.tonemap_exposure_slider._step
    )
