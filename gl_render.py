"""Render the two torn meshes (region_stereo.py) into another view with OpenGL.

Everything is drawn into one image. The depth buffer is divided into slices, one per source: whatever the main mesh
covers hides the other mesh, which hides the fill. Within a slice the closest triangle wins.

The tears do not follow the contours of the objects exactly, so the background next to a tear can have a seam of object
pixels, which would float beside the object in other views. Both meshes are therefore drawn without this strip first;
the strip is only used where neither of them covers the view.

A mesh of points (region_stereo.py, move = "point") also knows its triangles from before it was torn (``sheets``). They
close the tears with stretched background, which looks better than the gap triangles. The other mesh can still have
triangles that are stretched between object and background; they come last.

The images are mapped affinely inside each triangle, not with perspective, so every vertex has w = 1.
"""

from __future__ import annotations

import functools
import os

import moderngl
import numpy as np
import torch

NONE, LEFT, RIGHT, FILL, HOLE = range(5)  # source of a pixel; HOLE: within the field of view, but nothing drawn
WIRE_LEFT, WIRE_RIGHT = 5, 6  # an edge of a triangle of the Left / Right mesh, see draw_wire
SLICES = 7
STEEP = 1.0  # change of the disparity (px per px) from which a triangle counts as stretched between two objects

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
uniform float bias;       // moved this much closer (the edges of the triangles, see draw_wire)
in vec2 src;
in float d;
noperspective out vec2 v_src, v_tex;
noperspective out float v_behind, v_d;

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
    v_d = d;
    v_tex = vec2(src.x + tex_shift * d, src.y);
    // row 0 of the image is the first row in memory
    gl_Position = vec4((to + 0.5) / size * 2.0 - 1.0, (slice + 0.998 * depth + 0.001) / slices * 2.0 - 1.0 - bias, 1.0);
}
"""

FRAGMENT = """
#version 330
uniform sampler2D image;
uniform sampler2D strips;  // see STRIP_GEOMETRY
uniform bool cut;          // leave out the background next to the tears
uniform float steep;       // leave out triangles whose disparity changes faster than this (px per px; 0 = none)
uniform vec2 size;
uniform bool gaps;  // triangles across the tears: they have no area in src
uniform bool ccw;   // winding of the mesh in src
uniform int source;
uniform bool wire;  // the edges of the triangles: only the source changes, see draw_wire
noperspective in vec2 v_src, v_tex;
noperspective in float v_behind, v_d;
out vec4 color;

void main() {
    if (wire) {
        if (gl_FrontFacing != ccw || v_behind > 0.0) discard;  // turned over
        color = vec4(0.0, 0.0, 0.0, float(source) / 255.0);
        return;
    }
    // drop triangles that are turned over
    vec2 dx = dFdx(v_src), dy = dFdy(v_src);
    if (gaps ? gl_FrontFacing != ccw : dx.x * dy.y - dx.y * dy.x <= 0.0) discard;
    if (v_behind > 0.0) discard;
    if (steep > 0.0) {
        vec2 change = vec2(dFdx(v_d), dFdy(v_d));
        vec2 slope = vec2(change.x * dy.y - change.y * dx.y, dx.x * change.y - dy.x * change.x);
        if (length(slope) > steep * (dx.x * dy.y - dx.y * dy.x)) discard;
    }
    if (cut && v_d < textureLod(strips, (v_src + 0.5) / size, 0.0).r) discard;
    vec3 rgb = vec3(0.0);
    if (source != 4) {  // 4 = HOLE
        if (any(lessThan(v_tex, vec2(-0.01))) || any(greaterThan(v_tex, size - 0.99))) discard;
        rgb = textureLod(image, (v_tex + 0.5) / size, 0.0).rgb;
    }
    color = vec4(rgb, float(source) / 255.0);
}
"""

# Strips around the tears, in the image the mesh lies on. Their value is the disparity halfway between both sides of the
# tear: what is below it belongs to the background.
STRIP_VERTEX = """
#version 330
in vec2 src;
in float d;
out vec2 g_src;
out float g_d;
void main() { g_src = src; g_d = d; }
"""

STRIP_GEOMETRY = """
#version 330
layout(triangles) in;  // the triangles across the tears: two corners at the same place, with different disparities
layout(triangle_strip, max_vertices = 4) out;
uniform vec2 size;
uniform float width;  // of the strip on each side of the tear
uniform float jump;   // smallest difference of the disparities
in vec2 g_src[];
in float g_d[];
flat out float middle;

void main() {
    for (int k = 0; k < 3; k++) {
        int a = k, b = (k + 1) % 3, c = (k + 2) % 3;
        if (g_src[a] != g_src[b] || g_src[a] == g_src[c] || abs(g_d[a] - g_d[b]) < jump) continue;
        vec2 u = width * normalize(g_src[c] - g_src[a]), n = vec2(-u.y, u.x);
        vec2 corner[4] = vec2[](g_src[a] - u - n, g_src[a] - u + n, g_src[c] + u - n, g_src[c] + u + n);
        for (int i = 0; i < 4; i++) {
            middle = 0.5 * (g_d[a] + g_d[b]);
            gl_Position = vec4((corner[i] + 0.5) / size * 2.0 - 1.0, 0.0, 1.0);
            EmitVertex();
        }
        EndPrimitive();
        return;
    }
}
"""

STRIP_FRAGMENT = """
#version 330
flat in float middle;
out float value;
void main() { value = middle; }
"""


@functools.cache
def _context() -> moderngl.Context:
    ctx = moderngl.create_context(standalone=True, **({} if os.name == "nt" else {"backend": "egl"}))
    ctx.gc_mode = "auto"  # free the GPU memory together with the Python objects
    return ctx


@functools.cache
def _program() -> moderngl.Program:
    return _context().program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)


@functools.cache
def _strip_program() -> moderngl.Program:
    return _context().program(vertex_shader=STRIP_VERTEX, geometry_shader=STRIP_GEOMETRY,
                              fragment_shader=STRIP_FRAGMENT)


@functools.lru_cache(maxsize=2)
def _framebuffer(W: int, H: int) -> moderngl.Framebuffer:
    ctx = _context()
    return ctx.framebuffer([ctx.renderbuffer((W, H), 4)], ctx.depth_renderbuffer((W, H)))


class MeshRenderer:
    """Left and Right image with their meshes, on the GPU."""

    def __init__(self, images, meshes, cams, baseline: float, doffs: float, cut: float = 2.0,
                 cut_jump: float = 8.0):
        """images ((H, W, 3) uint8), meshes, cams: of Left and Right; cams = (K (3, 3), centre (3,) in mm).
        Depth of a vertex in its camera: z = baseline * f / (d + doffs).
        cut: width (px) of the background left out next to the tears (0 = none), where the disparities of both sides
        differ by at least ``cut_jump``."""
        ctx, prog = _context(), _program()
        self.H, self.W, _ = images[0].shape
        self.cams = [(K.cpu().numpy(), c.cpu().numpy()) for K, c in cams]
        self.baseline, self.doffs = baseline, doffs
        self.cut = cut > 0
        self.images, self.strips, self.ccw, self.d_max = [], [], [], []
        self.parts = dict(tris=[], gaps=[], sheets=[])
        for img, mesh in zip(images, meshes):
            tex = ctx.texture((self.W, self.H), 3, img, alignment=1)
            tex.filter = moderngl.LINEAR, moderngl.LINEAR
            tex.repeat_x = tex.repeat_y = False
            self.images.append(tex)
            src, tris = mesh.src.cpu().numpy(), mesh.tris.cpu().numpy()
            verts = ctx.buffer(np.column_stack([src, mesh.d.cpu().numpy()]).astype(np.float32))
            for name, t in (("tris", tris), ("gaps", mesh.gaps.cpu().numpy()), ("sheets", mesh.sheets.cpu().numpy())):
                t = np.ascontiguousarray(t, np.int32)
                self.parts[name].append(ctx.vertex_array(prog, [(verts, "2f 1f", "src", "d")], ctx.buffer(t))
                                        if len(t) else None)
            if self.cut:
                self.strips.append(self._draw_strips(verts, mesh.gaps.cpu().numpy().astype(np.int32), cut, cut_jump))
            a, b, c = (src[tris[:, k]].astype(np.float64) for k in range(3))
            self.ccw.append(bool(((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum() > 0))
            self.d_max.append(float(mesh.d.max()))

    def _draw_strips(self, verts: moderngl.Buffer, gaps: np.ndarray, width: float, jump: float) -> moderngl.Texture:
        ctx, prog = _context(), _strip_program()
        tex = ctx.texture((self.W, self.H), 1, dtype="f2")
        tex.filter = moderngl.NEAREST, moderngl.NEAREST
        tex.repeat_x = tex.repeat_y = False
        fbo = ctx.framebuffer([tex])
        fbo.use()
        fbo.clear()
        if len(gaps):
            prog["size"], prog["width"], prog["jump"] = (self.W, self.H), width, jump
            ctx.enable_only(moderngl.BLEND)
            ctx.blend_equation = moderngl.MAX  # the closest object, where strips overlap
            ctx.vertex_array(prog, [(verts, "2f 1f", "src", "d")], ctx.buffer(gaps)).render()
        return tex

    def _draw(self, which: int, part: str, slice_: int, source: int, K: np.ndarray, centre: np.ndarray,
              image: int | None = None, cut: bool = False, steep: float = 0.0, wire: bool = False) -> None:
        """Draw a part of mesh ``which`` (0 = Left, 1 = Right), "tris", "gaps" or "sheets", with the colours of
        ``image`` (default: the image the mesh lies on). cut: without the background next to the tears. steep: without
        triangles whose disparity changes faster than this (0 = all)."""
        vao = self.parts[part][which]
        if vao is None:
            return
        prog, (K0, c0) = _program(), self.cams[which]
        image = which if image is None else image
        move, bf = c0 - centre, self.baseline * K0[0, 0]
        z_min = bf / max(self.d_max[which] + self.doffs, 0.1) + move[2]  # of the closest vertex, in the target camera
        values = dict(size=(self.W, self.H), f=(K0[0, 0], K0[1, 1]), c=(K0[0, 2], K0[1, 2]), f_to=(K[0, 0], K[1, 1]),
                      c_to=(K[0, 2], K[1, 2]), move=tuple(move), bf=bf, doffs=self.doffs, tex_shift=which - image,
                      inv_max=1 / max(z_min, 1.0), slice=slice_, slices=SLICES, gaps=part == "gaps",
                      ccw=self.ccw[which], source=source, image=0, strips=1, cut=cut, steep=steep, wire=wire,
                      bias=2e-4 if wire else 0.0)
        for name, value in values.items():
            prog[name] = value
        self.images[image].use()
        if cut:
            self.strips[which].use(1)
        vao.render()

    def draw(self, K: torch.Tensor, centre: torch.Tensor, main: int, fill_images: list[int]) -> None:
        """Draw the view of the camera (K, centre); it stays on the GPU until ``read``.

        main: the mesh that is used wherever it covers the view (0 = Left, 1 = Right).
        fill_images: the images that colour the gap triangles of the main mesh, the preferred one first ([] = no fill).
                     Only whether there are any matters for a mesh with sheets.
        """
        K, centre = K.cpu().numpy(), centre.cpu().numpy()
        ctx, fbo = _context(), _framebuffer(self.W, self.H)
        fbo.use()
        fbo.clear()
        ctx.enable_only(moderngl.DEPTH_TEST)
        sheets = bool(fill_images) and any(self.parts["sheets"])
        for k, cut in enumerate((True, False) if self.cut else (False,)):
            self._draw(main, "tris", 2 * k, LEFT + main, K, centre, cut=cut)
            self._draw(1 - main, "tris", 2 * k + 1, LEFT + 1 - main, K, centre, cut=cut, steep=STEEP if sheets else 0.0)
        if sheets:
            self._draw(main, "sheets", 4, FILL, K, centre)
            self._draw(1 - main, "sheets", 5, FILL, K, centre)
            self._draw(1 - main, "tris", 5, LEFT + 1 - main, K, centre)
        else:
            for k, image in enumerate(fill_images):
                self._draw(main, "gaps", 4 + k, FILL, K, centre, image)
        for which in (0, 1):
            self._draw(which, "gaps", 6, HOLE, K, centre)

    def draw_wire(self, K: torch.Tensor, centre: torch.Tensor, main: int) -> None:
        """After ``draw``: the edges of the triangles of both meshes that can be seen, as source WIRE_LEFT / WIRE_RIGHT
        (the colours stay). Those of the other mesh only where the main one does not cover the view, as in draw."""
        K, centre = K.cpu().numpy(), centre.cpu().numpy()
        ctx = _context()
        _framebuffer(self.W, self.H).use()
        ctx.enable_only(moderngl.DEPTH_TEST | moderngl.BLEND)
        ctx.blend_func = moderngl.ZERO, moderngl.ONE, moderngl.ONE, moderngl.ZERO  # colour kept, source replaced
        ctx.wireframe = True
        try:
            for slice_, which in enumerate((main, 1 - main)):
                self._draw(which, "tris", slice_, WIRE_LEFT + which, K, centre, wire=True)
        finally:
            ctx.wireframe = False
            ctx.blend_func = moderngl.DEFAULT_BLENDING

    def read(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The view drawn last: (image (1, 3, H, W) in [0, 1], source (H, W) uint8: NONE, LEFT, RIGHT, FILL or HOLE, after
        draw_wire also WIRE_LEFT and WIRE_RIGHT)."""
        fbo = _framebuffer(self.W, self.H)
        out = np.frombuffer(fbo.read(components=4, alignment=1), np.uint8).reshape(self.H, self.W, 4)
        out = torch.from_numpy(out.copy())
        return out[..., :3].permute(2, 0, 1)[None].float() / 255, out[..., 3]


def wait() -> None:
    """Until the GPU has finished everything that was uploaded and drawn."""
    _context().finish()
