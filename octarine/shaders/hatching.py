"""Screen-space hatching and stippling for the viewer.

Redraws the shading of objects the way a pen-and-ink illustration would:
with parallel lines (hatching) or dots (stippling) that get denser the
darker the surface is. Hatching adds a second set of lines at right angles
in the shadows (cross-hatching) and a third in the deepest ones.

What this is good for:

- Shape that survives printing. The shading of a large, pale mesh - a brain
  region, say - tends to wash out on paper, and is lost entirely in black
  and white. Ink strokes keep it readable, and with `fill` the colors can
  be dropped altogether for a black-and-white drawing.
- A visual style that sets something apart, e.g. hatched context meshes
  behind neurons drawn in plain color.

What it is not good for: objects only a few pixels wide, such as the
neurites of a neuron at a typical zoom. There is no room for a pattern
there, and the strokes just make the object look speckled.

The pattern is laid out on the screen, not on the surface: it does not move
with the object. That is fine for still images, but in an animation the
object appears to turn underneath the strokes.

Like the other depth-based passes this applies to the whole rendered image;
only pixels covered by something that writes depth are hatched, i.e. the
background and meshes with a transparent alpha mode are left alone.
"""

import pygfx as gfx

from .depth_pass import DepthEffectPass, physical_rgba
from .depth_wgsl import DEPTH_WGSL, VIEW_POS_WGSL, VIEW_NORMAL_WGSL

#: The patterns `HatchingPass` can draw.
HATCHING_STYLES = ("lines", "dots")

#: Where `HatchingPass` takes the darkness of a surface from.
HATCHING_TONES = ("image", "light")


class HatchingPass(DepthEffectPass):
    """A hatching / stippling post-processing pass.

    Draws ink strokes over objects wherever they are dark: the darker, the
    more ink. The background is left alone.

    Parameters
    ----------
    camera :    pygfx.Camera
                The camera used to render the scene. Needed for
                `tone="light"`, which works from the surface's orientation.
    style :     "lines" | "dots"
                "lines" draws hatching: parallel lines that get wider the
                darker the surface, plus a second set at right angles in
                the shadows and a third in the deepest ones. "dots" draws
                stippling: randomly placed dots that grow with darkness.
    color :     str | tuple
                Color of the ink. The alpha channel doubles as the strength
                of the effect, i.e. "#0008" gives lighter strokes.
    spacing :   float
                Distance between lines (or dots) in physical pixels. Line
                widths and dot sizes scale with it.
    angle :     float
                Direction of the first set of lines in degrees,
                counter-clockwise from horizontal. 45 runs from the bottom
                left to the top right. Ignored for "dots".
    density :   float
                Scales how much ink a given darkness gets: below 1 for
                lighter, above 1 for heavier shading.
    tone :      "image" | "light"
                Where the darkness comes from. "image" uses the brightness
                of the rendered pixel, so the strokes follow the scene's
                lights - and also its colors, i.e. a dark object is hatched
                heavily even where it is lit. "light" uses a fixed light
                from the top left of the view instead, which ignores colors
                and only depends on the shape.
    fill :      None | str | tuple
                None (default) draws the strokes over the objects' own
                colors. A color (e.g. "white") replaces them, for a drawing
                in ink only.

    """

    uniform_type = dict(
        DepthEffectPass.uniform_type,
        color="4xf4",
        fill_color="4xf4",
        spacing="f4",
        angle="f4",
        density="f4",
        dots="f4",
        light_tone="f4",
    )

    wgsl = (
        DEPTH_WGSL
        + VIEW_POS_WGSL
        + VIEW_NORMAL_WGSL
        + """
        // Two pseudo-random numbers in [0, 1) per integer cell (PCG hash),
        // for placing the dots. Integer-based, so the same on every GPU.
        fn hash2(cell: vec2i) -> vec2f {
            var v = bitcast<vec2u>(cell) * 1664525u + 1013904223u;
            v.x += v.y * 1664525u;
            v.y += v.x * 1664525u;
            v = v ^ (v >> vec2u(16u));
            v.x += v.y * 1664525u;
            v.y += v.x * 1664525u;
            v = v ^ (v >> vec2u(16u));
            return vec2f(v & vec2u(0xffffu)) / 65536.0;
        }

        // Ink coverage (0-1) of a set of parallel lines through pixel `p`.
        // `angle` is the direction of the lines (radians, counter-clockwise
        // from horizontal - screen y points down, hence the sign) and
        // `width` their width as a fraction of the spacing `s`. Edges are
        // anti-aliased over a pixel. A line thinner than that is drawn one
        // pixel wide and correspondingly faint, so that it covers what it
        // should: lines fade in smoothly as the surface darkens, and add up
        // to the same amount of ink at any resolution.
        fn lines(p: vec2f, angle: f32, s: f32, width: f32) -> f32 {
            let across = vec2f(sin(angle), cos(angle));
            let dist = abs(fract(dot(p, across) / s) - 0.5) * s;
            let w = width * s;
            let w_drawn = max(w, 1.0);
            return clamp(0.5 * w_drawn - dist + 0.5, 0.0, 1.0) * (w / w_drawn);
        }

        // Ink coverage of randomly placed dots, one per cell of size `s`,
        // whose area is `area` times that of the cell. The dots are jittered
        // within their cells by up to 0.35 of a cell, and are at most ~0.5
        // of a cell in radius plus half a pixel of anti-aliasing. Unless the
        // cells are tiny, a dot hence reaches less than half a cell into its
        // neighbours, and only the 2x2 cells nearest to `p` can cover it.
        // Below ~3.5 px we fall back to all 3x3. Like thin lines, dots
        // smaller than a pixel are drawn at a pixel and faint instead.
        fn dots(p: vec2f, s: f32, area: f32) -> f32 {
            if (area <= 0.0) {
                return 0.0;
            }
            let q = p / s;
            let cell = vec2i(floor(q));
            // -1 or 0 per axis: towards the nearer neighbour
            var first = cell + vec2i(floor(fract(q) - 0.5));
            var n = 1;
            if (s < 3.5) {
                first = cell - 1;
                n = 2;
            }
            let r_true = s * sqrt(area / 3.14159265);
            let r = max(r_true, 0.6);
            let faint = (r_true / r) * (r_true / r);
            var ink = 0.0;
            for (var j = 0; j <= n; j += 1) {
                for (var i = 0; i <= n; i += 1) {
                    let c = first + vec2i(i, j);
                    let centre = (vec2f(c) + 0.5 + 0.7 * (hash2(c) - 0.5)) * s;
                    ink = max(ink, clamp(r - length(p - centre) + 0.5, 0.0, 1.0));
                }
            }
            return ink * faint;
        }

        @fragment
        fn fs_main(varyings: Varyings) -> @location(0) vec4<f32> {
            let tex_index = vec2i(varyings.position.xy);
            let color = textureLoad(colorTex, tex_index, 0);
            let depth = textureLoad(depthTex, tex_index, 0);
            if (depth >= 1.0) {
                return color;  // background: nothing to shade
            }

            // How dark the surface is, from 0 (white) to 1 (black)
            var dark = 0.0;
            if (u_effect.light_tone > 0.5) {
                // A light from the top left, slightly towards the viewer,
                // plus a little ambient light so nothing is solid black
                let pos = to_view_pos(varyings.texCoord, depth);
                let normal = view_normal_at(tex_index, depth, pos);
                let light = normalize(vec3f(-0.4, 0.5, 0.75));
                dark = 1.0 - (0.15 + 0.85 * max(dot(normal, light), 0.0));
            } else {
                // The brightness of the pixel as we see it: the image is
                // still linear here, so encode it first (roughly sRGB)
                let lum = dot(color.rgb, vec3f(0.2126, 0.7152, 0.0722));
                dark = 1.0 - pow(clamp(lum, 0.0, 1.0), 1.0 / 2.2);
            }
            dark = clamp(dark * u_effect.density, 0.0, 1.0);

            let p = varyings.position.xy;
            let s = u_effect.spacing;
            var ink = 0.0;
            if (u_effect.dots > 0.5) {
                // Dots start in the mid tones and cover up to ~80% of the
                // area in the deepest shadows
                ink = dots(p, s, 0.8 * clamp((dark - 0.15) / 0.85, 0.0, 1.0));
            } else {
                // Each set of lines starts thin at a darker tone than the
                // last and grows to half the spacing: light areas get one
                // set, shadows a cross-hatch, the deepest shadows a third
                let a = radians(u_effect.angle);
                let w1 = 0.5 * clamp((dark - 0.2) / 0.6, 0.0, 1.0);
                let w2 = 0.5 * clamp((dark - 0.5) / 0.4, 0.0, 1.0);
                let w3 = 0.5 * clamp((dark - 0.75) / 0.25, 0.0, 1.0);
                ink = lines(p, a, s, w1);
                if (w2 > 0.0) {
                    ink = max(ink, lines(p, a + 1.5707963, s, w2));
                }
                if (w3 > 0.0) {
                    ink = max(ink, lines(p, a + 0.7853982, s, w3));
                }
            }

            // `u_effect.color` and `fill_color` are already physical (see
            // their setters). Without a fill, its alpha is 0.
            let base = mix(color.rgb, u_effect.fill_color.rgb, u_effect.fill_color.a);
            let strength = ink * u_effect.color.a;
            return vec4f(mix(base, u_effect.color.rgb, strength), color.a);
        }
    """
    )

    def __init__(
        self,
        camera,
        style="lines",
        color="#000",
        spacing=6.0,
        angle=45.0,
        density=1.0,
        tone="image",
        fill=None,
    ):
        super().__init__(camera)
        self.style = style
        self.color = color
        self.spacing = spacing
        self.angle = angle
        self.density = density
        self.tone = tone
        self.fill = fill

    @property
    def style(self):
        """The pattern: "lines" (hatching) or "dots" (stippling)."""
        return self._style

    @style.setter
    def style(self, value):
        if value not in HATCHING_STYLES:
            raise ValueError(
                f"style must be one of {HATCHING_STYLES}, got {value!r}"
            )
        self._style = value
        self._uniform_data["dots"] = float(value == "dots")

    @property
    def color(self):
        """Color of the ink; its alpha is the strength of the effect."""
        return self._color

    @color.setter
    def color(self, value):
        self._color = gfx.Color(value)
        self._uniform_data["color"] = physical_rgba(self._color)

    @property
    def spacing(self):
        """Distance between lines or dots in physical pixels."""
        return float(self._uniform_data["spacing"])

    @spacing.setter
    def spacing(self, value):
        value = float(value)
        if value < 2:
            raise ValueError(f"spacing must be >= 2, got {value}")
        self._uniform_data["spacing"] = value

    @property
    def angle(self):
        """Direction of the lines in degrees, counter-clockwise from horizontal."""
        return float(self._uniform_data["angle"])

    @angle.setter
    def angle(self, value):
        self._uniform_data["angle"] = float(value)

    @property
    def density(self):
        """How much ink a given darkness gets (1 = default)."""
        return float(self._uniform_data["density"])

    @density.setter
    def density(self, value):
        value = float(value)
        if value < 0:
            raise ValueError(f"density must be >= 0, got {value}")
        self._uniform_data["density"] = value

    @property
    def tone(self):
        """Where the darkness comes from: "image" or "light"."""
        return self._tone

    @tone.setter
    def tone(self, value):
        if value not in HATCHING_TONES:
            raise ValueError(f"tone must be one of {HATCHING_TONES}, got {value!r}")
        self._tone = value
        self._uniform_data["light_tone"] = float(value == "light")

    @property
    def fill(self):
        """Color that replaces the objects' own, or None to keep theirs."""
        return self._fill

    @fill.setter
    def fill(self, value):
        self._fill = None if value is None else gfx.Color(value)
        # No fill = a fully transparent one, which the shader mixes in as
        # nothing
        self._uniform_data["fill_color"] = (
            (0.0, 0.0, 0.0, 0.0) if value is None else physical_rgba(self._fill)
        )

    def __repr__(self):
        return (
            f"<{self.__class__.__name__} style={self.style!r} "
            f"spacing={self.spacing} at {hex(id(self))}>"
        )
