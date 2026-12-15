"""Temporal accumulation: a still image that keeps getting better.

Every frame samples each pixel at one point only - its center - which is what
leaves edges jagged and noisy effects (ambient occlusion, soft shadows) grainy.
Supersampling fixes both by rendering more points per pixel at once, at a
price paid on every frame. Games mostly do it over time instead: shift the
camera by a fraction of a pixel from one frame to the next and average the
frames. Each frame costs no more than before, and while nothing moves the
average converges to a supersampled image.

This pass does the averaging; the viewer does the shifting (see
`Viewer.set_accumulation`, and `jitter` below for the sequence of shifts) and
tells the pass when the image has changed and the average has to start over.

The average is a running one: frame `n` after a restart is blended in with a
weight of `1 / (n + 1)`, i.e. all frames so far count the same - but never
less than `1 / frames`. Past that point it becomes an exponential average
that forgets old frames, so that a change nobody told us about (e.g. a pygfx
object edited directly) still fades in within about `frames` frames rather
than being averaged away.
"""

from pygfx.renderers.wgpu import EffectPass
from pygfx.renderers.wgpu.engine.effectpasses import FullQuadPass

from ._textures import create_texture_pair


def _halton(index, base):
    """Element `index` (from 1) of the Halton sequence in `base`, in [0, 1)."""
    result, f = 0.0, 1.0
    while index > 0:
        f /= base
        result += f * (index % base)
        index //= base
    return result


def jitter(i, frames):
    """The sub-pixel shift for frame `i` after a restart, in pixels.

    The first frame is not shifted at all, so that it looks exactly like an
    ordinary one. After that come the points of a 2-3 Halton sequence - a
    standard choice for this because each successive point falls into the
    biggest gap left by the ones before - centered on the pixel and cycling
    through `frames` of them.
    """
    if i == 0 or frames < 2:
        return 0.0, 0.0
    k = (i - 1) % max(frames - 1, 1) + 1
    return _halton(k, 2) - 0.5, _halton(k, 3) - 0.5


class AccumulationPass(EffectPass):
    """Average the frames rendered while nothing changes.

    Parameters
    ----------
    frames :    int
                How many frames to average: the image stops getting better
                after that many. 16 removes nearly all jaggies and most of
                the noise; more helps noisy effects further.

    """

    USES_DEPTH = False

    class _BlendPass(FullQuadPass):
        """Blend the new frame into the running average.

        Writes the result twice in one go: to the output, and to the history
        texture the next frame blends into.
        """

        uniform_type = dict(weight="f4")

        wgsl = """
            struct BlendOut {
                @location(0) color: vec4<f32>,
                @location(1) history: vec4<f32>,
            };

            @fragment
            fn fs_main(varyings: Varyings) -> BlendOut {
                let idx = vec2i(varyings.position.xy);
                let color = textureLoad(colorTex, idx, 0);
                let history = textureLoad(historyTex, idx, 0);
                let blended = mix(history, color, u_effect.weight);
                return BlendOut(blended, blended);
            }
        """

    def __init__(self, frames=16):
        super().__init__()
        self.frames = frames
        self._blend_pass = self._BlendPass()
        self._textures = self._views = ()
        self._key = None  # (size, format) the textures were made for
        self._index = 0  # frames rendered since the last restart
        self._front = 0  # which of the two textures holds the average

    @property
    def frames(self):
        """How many frames to average."""
        return self._frames

    @frames.setter
    def frames(self, value):
        value = int(value)
        if value < 1:
            raise ValueError(f"frames must be >= 1, got {value}")
        self._frames = value

    @property
    def count(self):
        """How many frames have been averaged since the last restart."""
        return min(self._index, self._frames)

    @property
    def converged(self):
        """Whether more frames would no longer improve the image."""
        return self._index >= self._frames

    def offset(self):
        """The sub-pixel shift for the next frame, in pixels (see `jitter`).

        Frames keep being counted once the average has converged, so that
        the shifts keep cycling instead of settling on one - which an
        exponential average would slowly drift towards.
        """
        return jitter(self._index, self._frames)

    def reset(self):
        """Start the average over: the next frame replaces it."""
        self._index = 0

    def render(self, command_encoder, color_tex, depth_tex, target_tex):
        key = (tuple(color_tex.texture.size[:2]), color_tex.texture.format)
        if key != self._key:
            self._textures, self._views = create_texture_pair(self._device, *key)
            self._key = key
            self.reset()  # nothing to average with at a new size

        # All frames so far count the same, until there are `frames` of them
        self._blend_pass._uniform_data["weight"] = 1.0 / min(
            self._index + 1, self._frames
        )
        back = 1 - self._front
        self._blend_pass.render(
            command_encoder,
            colorTex=color_tex,
            historyTex=self._views[self._front],
            targetTex=target_tex,
            targetHistory=self._views[back],
        )
        self._front = back
        self._index += 1

    def __repr__(self):
        return (
            f"<{self.__class__.__name__} frames={self.frames} "
            f"count={self.count} at {hex(id(self))}>"
        )
