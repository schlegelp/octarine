"""Helpers for the off-screen textures that effect passes render into."""

import wgpu


def create_texture_pair(device, size, format):
    """Two 2D textures of `size` and `format` to render into and read from.

    Returns ``(textures, views)``.
    """
    textures = tuple(
        device.create_texture(
            size=(size[0], size[1], 1),
            format=format,
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT
            | wgpu.TextureUsage.TEXTURE_BINDING,
            dimension=wgpu.TextureDimension.d2,
        )
        for _ in range(2)
    )
    return textures, tuple(t.create_view() for t in textures)
