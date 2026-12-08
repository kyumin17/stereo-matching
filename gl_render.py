"""Render the two torn meshes (region_stereo.py) into another view with OpenGL.

Everything is drawn into one image. The depth buffer is divided into slices, one per source: whatever the main mesh
covers hides the other mesh, which hides the fill. Within a slice the closest triangle wins.

The images are mapped affinely inside each triangle, not with perspective, so every vertex has w = 1.
"""

from __future__ import annotations

import functools
import os

import moderngl
import numpy as np
import torch

NONE, LEFT, RIGHT, FILL, HOLE = range(5)  # source of a pixel; HOLE: within the field of view, but nothing drawn
SLICES = 5

VERTEX = """
#version 330
uniform vec2 size;        // image width, height
uniform vec2 f, c;        // intrinsics of the camera the mesh belongs to
uniform vec2 f_to, c_to;  // intrinsics of the target camera
uniform vec3 move;        // centre of the mesh's camera - centre of the target camera (mm)
uniform float bf, doffs;  // baseline * focal length; 1 / z = (d + doffs) / bf
uniform float tex_shift;  // texture position = src.x + tex_shift * d
uniform float inv_max;    // largest 1 / z in the target camera
uniform float slice, slices;
in vec2 src;
in float d;
noperspective out vec2 v_src, v_tex;
noperspective out float v_behind;

void main() {
    float inv = max(d + doffs, 0.1) / bf;
    float s = 1.0 + move.z * inv;    // z in the target camera / z in the mesh's camera
    v_behind = s < inv ? 1.0 : 0.0;  // closer than 1 mm to the target camera, or behind it
    s = max(s, inv);
    vec2 to = f_to * ((src - c) / f + move.xy * inv) / s + c_to;
    // pixel centres on the border of the mesh must not be lost to rounding
    to += 0.01 * (vec2(greaterThan(src, size - 1.001)) - vec2(lessThan(src, vec2(0.001))));
    float depth = 1.0 - clamp(inv / s / inv_max, 0.0, 1.0);  // 0 = close
    v_src = src;
    v_tex = vec2(src.x + tex_shift * d, src.y);
    // row 0 of the image is the first row in memory
    gl_Position = vec4((to + 0.5) / size * 2.0 - 1.0, (slice + 0.998 * depth + 0.001) / slices * 2.0 - 1.0, 1.0);
}
"""

FRAGMENT = """
#version 330
uniform sampler2D image;
uniform vec2 size;
uniform bool gaps;  // triangles across the tears: they have no area in src
uniform bool ccw;   // winding of the mesh in src
uniform int source;
noperspective in vec2 v_src, v_tex;
noperspective in float v_behind;
out vec4 color;

void main() {
    // drop triangles that are turned over
    vec2 dx = dFdx(v_src), dy = dFdy(v_src);
    if (gaps ? gl_FrontFacing != ccw : dx.x * dy.y - dx.y * dy.x <= 0.0) discard;
    if (v_behind > 0.0) discard;
    vec3 rgb = vec3(0.0);
    if (source != 4) {  // 4 = HOLE
        if (any(lessThan(v_tex, vec2(-0.01))) || any(greaterThan(v_tex, size - 0.99))) discard;
        rgb = textureLod(image, (v_tex + 0.5) / size, 0.0).rgb;
    }
    color = vec4(rgb, float(source) / 255.0);
}
"""


@functools.cache
def _context() -> moderngl.Context:
    ctx = moderngl.create_context(standalone=True, **({} if os.name == "nt" else {"backend": "egl"}))
    ctx.gc_mode = "auto"  # free the GPU memory together with the Python objects
    return ctx


@functools.cache
def _program() -> moderngl.Program:
    return _context().program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)


@functools.lru_cache(maxsize=2)
def _framebuffer(W: int, H: int) -> moderngl.Framebuffer:
    ctx = _context()
    return ctx.framebuffer([ctx.renderbuffer((W, H), 4)], ctx.depth_renderbuffer((W, H)))


class MeshRenderer:
    """Left and Right image with their meshes, on the GPU."""

    def __init__(self, images, meshes, cams, baseline: float, doffs: float):
        """images, meshes, cams: of Left and Right; cams = (K (3, 3), centre (3,) in mm).
        Depth of a vertex in its camera: z = baseline * f / (d + doffs)."""
        ctx, prog = _context(), _program()
        self.H, self.W = images[0].shape[-2:]
        self.cams = [(K.cpu().numpy(), c.cpu().numpy()) for K, c in cams]
        self.baseline, self.doffs = baseline, doffs
        self.images, self.tris, self.gaps, self.ccw, self.d_max = [], [], [], [], []
        for img, mesh in zip(images, meshes):
            rgb = (img[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()
            tex = ctx.texture((self.W, self.H), 3, rgb, alignment=1)
            tex.filter = moderngl.LINEAR, moderngl.LINEAR
            tex.repeat_x = tex.repeat_y = False
            self.images.append(tex)
            src, tris = mesh.src.cpu().numpy(), mesh.tris.cpu().numpy()
            verts = ctx.buffer(np.column_stack([src, mesh.d.cpu().numpy()]).astype(np.float32))
            for out, t in ((self.tris, tris), (self.gaps, mesh.gaps.cpu().numpy())):
                out.append(ctx.vertex_array(prog, [(verts, "2f 1f", "src", "d")], ctx.buffer(t.astype(np.int32)))
                           if len(t) else None)
            a, b, c = (src[tris[:, k]].astype(np.float64) for k in range(3))
            self.ccw.append(bool(((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum() > 0))
            self.d_max.append(float(mesh.d.max()))

    def _draw(self, which: int, gaps: bool, slice_: int, source: int, K: np.ndarray, centre: np.ndarray,
              image: int | None = None) -> None:
        """Draw the triangles or the gap triangles of mesh ``which`` (0 = Left, 1 = Right) with the colours of ``image``
        (default: the image the mesh lies on)."""
        vao = (self.gaps if gaps else self.tris)[which]
        if vao is None:
            return
        prog, (K0, c0) = _program(), self.cams[which]
        image = which if image is None else image
        move, bf = c0 - centre, self.baseline * K0[0, 0]
        z_min = bf / max(self.d_max[which] + self.doffs, 0.1) + move[2]  # of the closest vertex, in the target camera
        values = dict(size=(self.W, self.H), f=(K0[0, 0], K0[1, 1]), c=(K0[0, 2], K0[1, 2]), f_to=(K[0, 0], K[1, 1]),
                      c_to=(K[0, 2], K[1, 2]), move=tuple(move), bf=bf, doffs=self.doffs, tex_shift=which - image,
                      inv_max=1 / max(z_min, 1.0), slice=slice_, slices=SLICES, gaps=gaps, ccw=self.ccw[which],
                      source=source)
        for name, value in values.items():
            prog[name] = value
        self.images[image].use()
        vao.render()

    def render(self, K: torch.Tensor, centre: torch.Tensor, main: int, fill_images: list[int]):
        """View of the camera (K, centre).

        main: the mesh that is used wherever it covers the view (0 = Left, 1 = Right).
        fill_images: the images that colour the gap triangles of the main mesh, the preferred one first ([] = no fill).
        Returns (image (1, 3, H, W) in [0, 1], source (H, W) uint8: NONE, LEFT, RIGHT, FILL or HOLE).
        """
        K, centre = K.cpu().numpy(), centre.cpu().numpy()
        ctx, fbo = _context(), _framebuffer(self.W, self.H)
        fbo.use()
        fbo.clear()
        ctx.enable_only(moderngl.DEPTH_TEST)
        self._draw(main, False, 0, LEFT + main, K, centre)
        self._draw(1 - main, False, 1, LEFT + 1 - main, K, centre)
        for k, image in enumerate(fill_images):
            self._draw(main, True, 2 + k, FILL, K, centre, image)
        for which in (0, 1):
            self._draw(which, True, 4, HOLE, K, centre)
        out = np.frombuffer(fbo.read(components=4, alignment=1), np.uint8).reshape(self.H, self.W, 4)
        out = torch.from_numpy(out.copy())
        return out[..., :3].permute(2, 0, 1)[None].float() / 255, out[..., 3]
