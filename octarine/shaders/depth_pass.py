"""Shared plumbing for post-processing passes that read the depth buffer.

Passes that reconstruct view-space positions from depth (see
`octarine.shaders.depth_wgsl`) all need the same few things from the Python
side: the camera's inverse projection matrix, a scale for their depth
thresholds that works for orthographic cameras too, and a way to cope with
frames that have no depth buffer at all. `DepthEffectPass` provides them.
"""

from pygfx.renderers.wgpu import CopyPass, EffectPass


def physical_rgba(color):
    """A `gfx.Color` as linear (physical) RGB plus its alpha.

    Effect passes see the linear image - the sRGB encode only happens in
    pygfx's final composition step - so colors have to go into their
    uniforms linearized.
    """
    return (*color.to_physical(), color.a)


class DepthEffectPass(EffectPass):
    """Base class for effect passes that work from the depth buffer.

    Subclasses get two uniforms filled in at render time:

    - `projection_transform_inv`: what `depth_wgsl`'s snippets use to map
      depth back to view-space positions
    - `ortho_scale`: the visible height of the view for an orthographic
      camera, 0 for a perspective one. Thresholds that scale with the
      distance to the camera use this instead with orthographic cameras,
      where pygfx parks the camera in the middle of the scene and the
      distance is meaningless.

    If a frame was rendered without depth, the image is passed through
    unchanged.

    Parameters
    ----------
    camera :    pygfx.Camera
                The camera used to render the scene.

    """

    USES_DEPTH = True

    uniform_type = dict(
        EffectPass.uniform_type,
        projection_transform_inv="4x4xf4",
        ortho_scale="f4",
    )

    def __init__(self, camera):
        super().__init__()
        self.camera = camera
        self._copy_pass = None  # only used if there is no depth buffer

    def render(self, command_encoder, color_tex, depth_tex, target_tex):
        if depth_tex is None:
            # Nothing was rendered with depth - pass the image through
            if self._copy_pass is None:
                self._copy_pass = CopyPass()
            self._copy_pass.render(command_encoder, color_tex, None, target_tex)
            return

        # The camera matrices are only final at render time
        self._uniform_data["projection_transform_inv"] = (
            self.camera.projection_matrix_inverse.T
        )
        if getattr(self.camera, "fov", 0) == 0:
            zoom = getattr(self.camera, "zoom", 1) or 1
            self._uniform_data["ortho_scale"] = (
                abs(float(self.camera.height) / zoom) or 1.0
            )
        else:
            self._uniform_data["ortho_scale"] = 0.0

        super().render(command_encoder, color_tex, depth_tex, target_tex)
