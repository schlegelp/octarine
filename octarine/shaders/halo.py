"""Screen-space halos for the viewer.

Draws a band of color *behind* each object: on the background around its
silhouette, and on any surface that lies further back where the object
passes in front of it. The object itself is never painted over, which is
what sets this apart from an outline (see `octarine.shaders.outline`):

- An outline is drawn astride an edge, i.e. half of it lands on the object.
  On a thin object - a neurite a few pixels wide, a fibre, a wire - that
  half is most of the object, and its color is lost under the line.
- A halo only ever grows outwards, so a thin object keeps every one of its
  pixels and gains a dark (or light) border on top. It reads bolder, keeps
  its color, and stands out against a background of similar brightness -
  e.g. a pale object on white paper.

Where one object passes in front of another, the halo lands on the one
behind, which separates the two and shows which is in front (the "haloed
line" of technical illustration, Appel et al. 1979). What it draws there can
differ from what it draws on the background (see `HaloPass.behind`): the
same color, nothing at all, or a gap - the background showing through, so
that the object behind looks cut where the one in front crosses it. A dark
border around objects plus white gaps at crossings is the classic style of
pen-and-ink drawings of e.g. neurons.

Like the outline and ambient occlusion passes this works purely from the
depth buffer, so the same caveats apply: as a screen-space effect it applies
to the entire rendered image, and objects that do not write depth (e.g.
meshes with transparent alpha modes) neither cast a halo nor receive one.
"""

import math
import warnings

import pygfx as gfx

from ..utils import as_color_list

from .depth_pass import DepthEffectPass, physical_rgba
from .depth_wgsl import DEPTH_WGSL, VIEW_POS_WGSL, VIEW_NORMAL_WGSL

#: Largest halo the shader will draw, in physical pixels. Supersampled
#: screenshots scale the thickness up (see `PIXEL_SCALED_EFFECT_PARAMS` in
#: `octarine.viewer`), so this leaves room for e.g. a 4 px halo at 4x
#: supersampling. It only sizes the shader's table of offsets: the search
#: stops at the actual thickness, which is a uniform, so changing that never
#: recompiles.
MAX_RADIUS = 16


def _disc_offsets(radius):
    """Every pixel offset within `radius` (plus half a pixel), nearest first.

    The shader walks this list in order and stops at the first hit, which -
    because the halo only weakens with distance - is also the strongest one.
    Searching the whole disc rather than a few directions is what keeps a
    thick halo round around small things, e.g. the tip of a thin branch.
    """
    r = int(math.ceil(radius + 0.5))
    offsets = [
        (dx, dy)
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
        if 0 < dx * dx + dy * dy <= (radius + 0.5) ** 2
    ]
    return sorted(offsets, key=lambda o: o[0] * o[0] + o[1] * o[1])


_OFFSETS = _disc_offsets(MAX_RADIUS)

#: What `HaloPass` can draw on objects that lie behind another one.
HALO_BEHIND = ("halo", "gap", "none")

#: How much `color="auto"` darkens the color of the object casting the halo.
#: Applied to linear (physical) values, i.e. 0.15 comes out at roughly 40%
#: of the original brightness once sRGB encoded.
AUTO_DARKEN = 0.15


class HaloPass(DepthEffectPass):
    """A halo post-processing pass.

    Paints a band of `color` around objects - on the background and on
    whatever lies behind them - without ever drawing over the objects
    themselves.

    Parameters
    ----------
    camera :    pygfx.Camera
                The camera used to render the scene. Needed to map depth
                values back to view-space positions.
    color :     str | tuple | "auto" | None
                Color of the halo. The alpha channel doubles as the strength
                of the effect, i.e. "#0008" gives a lighter halo. "auto"
                uses the color of the object casting the halo, darkened, so
                that differently colored objects keep their identity. None
                draws no halo on the background, e.g. for gaps only (see
                `behind`).
    thickness : float
                Width of the halo in physical pixels, at most 16. Note that
                supersampled screenshots scale this up, i.e. at 4x
                supersampling halos wider than 4 px get capped.
    softness :  float
                0 (default) gives the halo a hard edge; 1 fades it out
                linearly from the object to its outer rim. Values in
                between keep it solid for part of the way.
    depth_threshold : float
                How much further back a surface has to lie than the object
                in front of it to receive that object's halo, relative to
                its distance from the camera. Raise it if halos appear
                across the inside of a single object.
    behind :    "halo" | "gap" | "none"
                What to draw on objects that lie behind another one, where
                the one in front passes over them. "halo" (default) draws the
                halo there, too. "gap" shows the background instead, so the
                object behind looks cut - white gaps at crossings on a white
                background. "none" leaves them alone, which keeps dense
                scenes from filling up with halos.
    background : color | list of colors
                The background, for `behind="gap"`: one color, or two or
                four for a linear gradient (bottom to top; or bottom left,
                bottom right, top left and top right) - as in
                `gfx.BackgroundMaterial`. Fully transparent for screenshots
                with a transparent background. Passes made by the viewer
                keep this up to date by themselves (see `background_source`),
                unless it is given explicitly; on a pass of your own it
                stays at what you set (white by default).

    Attributes
    ----------
    background_source : callable | None
                If set, called on every render to get the current
                `background` - so that gaps follow changes to it, and turn
                into holes in screenshots with a transparent one. Only
                called while `behind="gap"`.
    debug :     bool
                If True, render the halo itself as white on black instead
                of drawing it over the scene.

    """

    uniform_type = dict(
        DepthEffectPass.uniform_type,
        color="4xf4",
        thickness="f4",
        softness="f4",
        depth_threshold="f4",
        auto_color="f4",
        behind="f4",
        # The background's corners for gaps, sRGB as in
        # `gfx.BackgroundMaterial`
        gap_bottom_left="4xf4",
        gap_bottom_right="4xf4",
        gap_top_left="4xf4",
        gap_top_right="4xf4",
        debug="f4",
    )

    wgsl = (
        DEPTH_WGSL
        + VIEW_POS_WGSL
        + VIEW_NORMAL_WGSL
        + f"const AUTO_DARKEN: f32 = {AUTO_DARKEN};\n"
        # `u_effect.behind` is the index into `HALO_BEHIND`
        + f"const BEHIND_GAP: f32 = {float(HALO_BEHIND.index('gap'))};\n"
        + f"const BEHIND_NONE: f32 = {float(HALO_BEHIND.index('none'))};\n"
        + f"const N_OFFSETS: i32 = {len(_OFFSETS)};\n"
        # Pixel offsets within the largest halo, nearest first (see
        # `_disc_offsets`)
        + f"const OFFSETS = array<vec2i, {len(_OFFSETS)}>("
        + ", ".join(f"vec2i({dx}, {dy})" for dx, dy in _OFFSETS)
        + ");\n"
        + """
        fn srgb_to_physical(c: vec3f) -> vec3f {
            let low = c / 12.92;
            let high = pow((c + 0.055) / 1.055, vec3f(2.4));
            return select(high, low, c <= vec3f(0.04045));
        }

        // The background behind this pixel: blended between the corner
        // colors in sRGB, then linearized - like `gfx.BackgroundMaterial`
        fn background_at(uv: vec2f) -> vec4f {
            let f = vec2f(uv.x, 1.0 - uv.y);  // y up, like the background
            let c = mix(
                mix(u_effect.gap_bottom_left, u_effect.gap_bottom_right, f.x),
                mix(u_effect.gap_top_left, u_effect.gap_top_right, f.x),
                f.y,
            );
            return vec4f(srgb_to_physical(c.rgb), c.a);
        }

        @fragment
        fn fs_main(varyings: Varyings) -> @location(0) vec4<f32> {
            let dims = vec2i(textureDimensions(depthTex));
            let tex_index = vec2i(varyings.position.xy);
            let color = textureLoad(colorTex, tex_index, 0);
            let depth = textureLoad(depthTex, tex_index, 0);
            let is_background = depth >= 1.0;

            // A pixel on an object only takes a halo (or gap) if asked for,
            // and only from a surface in front of its own - so an object is
            // never painted over by its own halo. And without a halo color,
            // there is nothing to draw on the background.
            let behind_none = u_effect.behind == BEHIND_NONE;
            let no_color = u_effect.color.a <= 0.0 && u_effect.auto_color < 0.5;
            if ((!is_background && behind_none) || (is_background && no_color)) {
                if (u_effect.debug > 0.5) {
                    return vec4f(0.0, 0.0, 0.0, 1.0);
                }
                return color;
            }

            // How far in front of this pixel's surface a neighbour has to
            // be. Scales with the distance to the camera, or with the view
            // height for an orthographic camera (see `DepthEffectPass`).
            var pos = vec3f(0.0);
            var normal = vec3f(0.0);
            var threshold = 0.0;
            if (!is_background) {
                pos = to_view_pos(varyings.texCoord, depth);
                normal = view_normal_at(tex_index, depth, pos);
                var scale = u_effect.ortho_scale;
                if (scale <= 0.0) {
                    scale = max(abs(pos.z), 1e-6);
                }
                threshold = u_effect.depth_threshold * scale;
            }

            // The halo's outer rim, half a pixel beyond its thickness so
            // that the last pixel is covered rather than cut in half
            let rim = u_effect.thickness + 0.5;
            let soft = max(u_effect.softness, 1e-3);

            // Walk outwards through the disc, nearest offsets first. The
            // halo only weakens with distance, so the first object pixel we
            // find decides it.
            var halo = 0.0;
            var caster = vec3f(0.0);  // color of the object casting it
            for (var i = 0; i < N_OFFSETS; i += 1) {
                let offset = OFFSETS[i];
                let dist = length(vec2f(offset));
                if (dist > rim) {
                    break;  // past the halo's rim: nothing here casts one
                }
                let idx = clamp(tex_index + offset, vec2i(0), dims - 1);
                let n_depth = textureLoad(depthTex, idx, 0);
                if (n_depth >= 1.0) {
                    continue;  // empty space casts nothing
                }
                if (!is_background) {
                    let n_pos = to_view_pos(
                        (vec2f(idx) + 0.5) / vec2f(dims), n_depth);
                    // In front of the tangent plane at this pixel, i.e. a
                    // different surface passing in front of this one.
                    // Comparing raw depth instead would have a curved
                    // surface cast a halo onto itself wherever it turns
                    // away from the camera - e.g. all around the rim of a
                    // sphere. (The normal faces the camera, +z.)
                    if (dot(normal, n_pos - pos) <= threshold) {
                        continue;
                    }
                }
                // Solid near the object, fading out towards the rim over
                // the last `softness` fraction of the halo
                halo = clamp((1.0 - dist / rim) / soft, 0.0, 1.0);
                caster = textureLoad(colorTex, idx, 0).rgb;
                break;
            }

            if (u_effect.debug > 0.5) {
                return vec4f(halo, halo, halo, 1.0);
            }
            if (halo <= 0.0) {
                return color;
            }

            // A gap: let the background show through, at full strength
            // whatever the halo's color. On a transparent background that
            // makes it a hole.
            if (!is_background && u_effect.behind == BEHIND_GAP) {
                let bg = background_at(varyings.texCoord);
                let a = mix(color.a, bg.a, halo);
                if (a <= 0.0) {
                    return vec4f(0.0);
                }
                let rgb = (color.rgb * color.a * (1.0 - halo)
                           + bg.rgb * bg.a * halo) / a;
                return vec4f(rgb, a);
            }

            // `u_effect.color` is already physical (see the `color` setter);
            // effect passes run on the linear image, before gamma
            var halo_rgb = u_effect.color.rgb;
            var strength = halo * u_effect.color.a;
            if (u_effect.auto_color > 0.5) {
                halo_rgb = caster * AUTO_DARKEN;
                strength = halo;
            }
            // Paint the halo over the pixel ("over" compositing with straight
            // alpha). On an opaque pixel this is a plain mix; on a transparent
            // background (screenshots with alpha) the halo brings its own
            // coverage and keeps its color instead of fading towards black.
            let alpha = strength + color.a * (1.0 - strength);
            if (alpha <= 0.0) {
                return color;
            }
            let rgb = (halo_rgb * strength
                       + color.rgb * color.a * (1.0 - strength)) / alpha;
            return vec4f(rgb, alpha);
        }
    """
    )

    def __init__(
        self,
        camera,
        color="#000",
        thickness=2.0,
        softness=0.0,
        depth_threshold=0.02,
        behind="halo",
        background="#fff",
        debug=False,
    ):
        super().__init__(camera)
        self.color = color
        self.thickness = thickness
        self.softness = softness
        self.depth_threshold = depth_threshold
        self.behind = behind
        self.background = background
        self.debug = debug
        self.background_source = None

    def render(self, command_encoder, color_tex, depth_tex, target_tex):
        if self._behind == "gap" and self.background_source is not None:
            self.background = self.background_source()
        super().render(command_encoder, color_tex, depth_tex, target_tex)

    @property
    def color(self):
        """Color of the halo, or "auto"; its alpha is the strength of the effect."""
        return self._color

    @color.setter
    def color(self, value):
        if isinstance(value, str) and value.lower() == "auto":
            self._color = "auto"
            self._uniform_data["auto_color"] = 1.0
            return
        self._uniform_data["auto_color"] = 0.0
        if value is None:
            # No halo on the background (the shader checks for alpha 0)
            self._color = None
            self._uniform_data["color"] = (0.0, 0.0, 0.0, 0.0)
            return
        self._color = gfx.Color(value)
        self._uniform_data["color"] = physical_rgba(self._color)

    @property
    def thickness(self):
        """Width of the halo in physical pixels."""
        return float(self._uniform_data["thickness"])

    @thickness.setter
    def thickness(self, value):
        value = float(value)
        if value <= 0:
            raise ValueError(f"thickness must be > 0, got {value}")
        if value > MAX_RADIUS:
            # Also reached by supersampled screenshots, which scale this up
            warnings.warn(
                f"Halo thickness {value:g} exceeds the maximum of "
                f"{MAX_RADIUS} physical pixels and has been capped.",
                stacklevel=2,
            )
            value = MAX_RADIUS
        self._uniform_data["thickness"] = value

    @property
    def softness(self):
        """How much of the halo fades out towards its rim, from 0 to 1."""
        return float(self._uniform_data["softness"])

    @softness.setter
    def softness(self, value):
        value = float(value)
        if not 0 <= value <= 1:
            raise ValueError(f"softness must be in [0, 1], got {value}")
        self._uniform_data["softness"] = value

    @property
    def depth_threshold(self):
        """Relative step in depth a surface needs to receive a halo."""
        return float(self._uniform_data["depth_threshold"])

    @depth_threshold.setter
    def depth_threshold(self, value):
        value = float(value)
        if value <= 0:
            raise ValueError(f"depth_threshold must be > 0, got {value}")
        self._uniform_data["depth_threshold"] = value

    @property
    def behind(self):
        """What to draw on objects behind another one: "halo", "gap" or "none"."""
        return self._behind

    @behind.setter
    def behind(self, value):
        if value not in HALO_BEHIND:
            raise ValueError(f"behind must be one of {HALO_BEHIND}, got {value!r}")
        self._behind = value
        self._uniform_data["behind"] = float(HALO_BEHIND.index(value))

    @property
    def background(self):
        """The background gaps show: four colors (corners, as in
        `gfx.BackgroundMaterial`)."""
        return self._background

    @background.setter
    def background(self, value):
        colors = as_color_list(value)
        if len(colors) == 1:
            colors = colors * 4
        elif len(colors) == 2:  # bottom, top
            colors = [colors[0], colors[0], colors[1], colors[1]]
        elif len(colors) != 4:
            raise ValueError(f"Need 1, 2 or 4 background colors, got {len(colors)}")
        self._background = colors
        for corner, color in zip(
            ("bottom_left", "bottom_right", "top_left", "top_right"), colors
        ):
            # sRGB: blended like this before being linearized in the shader
            self._uniform_data[f"gap_{corner}"] = color.rgba

    @property
    def debug(self):
        """Whether to render the halo itself instead of the scene."""
        return bool(self._uniform_data["debug"])

    @debug.setter
    def debug(self, value):
        self._uniform_data["debug"] = float(bool(value))

    def __repr__(self):
        return (
            f"<{self.__class__.__name__} color={self.color} "
            f"thickness={self.thickness} at {hex(id(self))}>"
        )
