"""Live demo page on http://localhost:8000:  python demo.py

Every frame is synthesized when it is shown: the page chooses the data set, the method (region / point, mesh built anew
for every frame / carried over between frames, see mesh_tracker.py) and the frame rate, and draws the time each frame
took next to it, with the CPU and GPU of this computer.

  * NeuralPassthrough: every sequence, one after another; synthesized eyes above, ground truth below
  * Middlebury: every scene, the camera moving evenly from the Left to the Right image; the real photo closest to
    it is shown next to it (views 1 and 5 are the input images). The scene is matched once, then only
    drawn from the moving camera; tracking does not apply (no video).

The option "삼각형 분할 선" draws the edges of the triangles: those that can be seen in the synthesized views, and
both meshes on the input images, in a row below.

A change of the method keeps the position in the data set, so both can be compared at the same frame. The next frame
is matched (CPU) while this one is drawn (GPU), in two threads.
"""

from __future__ import annotations

import ctypes
import http.server
import json
import os
import platform
import queue
import threading
import time
import traceback
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, NamedTuple

import cv2
import numpy as np
import torch

from eval_views import draw_view, make_renderer
from gl_render import WIRE_LEFT, WIRE_RIGHT, _context
from mesh_tracker import MeshTracker
from middlebury import list_scenes, load_multiview_scene, multiview_camera
from neural_passthrough import list_sequences, load_frame, num_frames
from region_stereo import match_stereo
from utils import to_bytes

PORT = 8000
SHRINK, FILL, EVERY = 3, "near", 30  # see eval_views.py / mesh_tracker.py
MOVE = 20  # [Middlebury] frames from one real photo to the next
HEIGHT = 540  # of each view in the frames sent to the page
JPEG = 85
PREFETCH = 4  # [NeuralPassthrough] frames loaded in advance
MESH_COLOURS = (0, 215, 255), (255, 200, 0)  # BGR: the edges of the Left (yellow) / Right (cyan) mesh

DATASETS = {
    "npt": dict(label="NeuralPassthrough (영상)", root="data/neural_passthrough", track=True),
    "middlebury": dict(label="Middlebury (시점 이동)", root="data/middlebury", track=False),
}


# ---------------- frames ----------------
def tile(img: np.ndarray, label: str, wire: np.ndarray | None = None, mesh=None) -> np.ndarray:
    """RGB image -> BGR tile HEIGHT px high, with a label in the upper left corner.
    wire: (H, W) source of each pixel from MeshRenderer.read; its edges of triangles are drawn in MESH_COLOURS.
    mesh: (Mesh, colour): its triangles are drawn as they lie in the image."""
    s = HEIGHT / img.shape[0]
    w = round(img.shape[1] * s)
    out = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (w, HEIGHT), interpolation=cv2.INTER_AREA)
    if wire is not None:  # resized as a coverage, so that the lines stay thin and unbroken
        for code, colour in zip((WIRE_LEFT, WIRE_RIGHT), MESH_COLOURS):
            out[cv2.resize((wire == code).astype(np.float32), (w, HEIGHT), interpolation=cv2.INTER_AREA) > 0.25] = colour
    if mesh is not None:
        m, colour = mesh
        tris = m.tris.cpu().numpy()
        edges = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1), axis=0)
        pts = np.rint(((m.src.cpu().numpy() + 0.5) * s - 0.5) * 16).astype(np.int32)  # 4 bits below the pixel
        cv2.polylines(out, list(pts[edges]), False, colour, 1, cv2.LINE_AA, shift=4)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(out, (0, 0), (tw + 16, th + 16), (0, 0, 0), -1)
    cv2.putText(out, label, (8, th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def grid(tiles: list[list[np.ndarray]]) -> np.ndarray:
    img = np.vstack([np.hstack(row) for row in tiles])
    h, w = tiles[0][0].shape[:2]
    for k in range(1, len(tiles)):  # lines between the views
        img[k * h - 1:k * h + 1] = 255
    for k in range(1, len(tiles[0])):
        img[:, k * w - 1:k * w + 1] = 255
    return img


def read_bytes(path: str, max_side: int | None = None) -> torch.Tensor:
    """For load_frame: (1, 3, H, W) uint8, a view of the decoded (H, W, 3) RGB image. Faster than load_image, which
    converts to float; cv2 also decodes without holding the GIL, so the frames load in parallel."""
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img).permute(2, 0, 1)[None]


def as_bytes(img: torch.Tensor) -> np.ndarray:
    """(1, 3, H, W) float in [0, 1] or uint8 from read_bytes -> (H, W, 3) uint8."""
    return np.ascontiguousarray(img[0].permute(1, 2, 0).numpy()) if img.dtype == torch.uint8 else to_bytes(img)


def ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1e3


def input_tiles(images: tuple, meshes: tuple) -> list[np.ndarray]:
    """The input images with their meshes."""
    return [tile(img, f"Input - {side} camera, mesh", mesh=(m, colour))
            for img, m, side, colour in zip(images, meshes, ("Left", "Right"), MESH_COLOURS)]


class Job(NamedTuple):
    """A matched frame, from the matching thread to the drawing thread."""

    key: tuple  # (dataset, move, track) it was matched with
    scene: dict
    images: tuple  # Left, Right (H, W, 3) uint8
    meshes: tuple  # from match_stereo; the same object for frames of the same match (Middlebury)
    targets: list  # cameras to draw, see draw_view
    compose: Callable  # ([(synthesized view, source of its pixels)], show the meshes) -> the frame (BGR)
    stats: dict  # name, load, match, mesh


class NeuralPassthrough:
    """The frames of all sequences, one after another."""

    def __init__(self):
        self.items = [(s, f) for s in list_sequences(DATASETS["npt"]["root"]) for f in range(num_frames(s))]
        self.pos, self.trackers, self.method = 0, None, None
        self.pool, self.next = ThreadPoolExecutor(3), {}  # loads the next frames while this one is matched

    def load(self, i: int):
        """Frame i; starts loading the PREFETCH frames after it."""
        ahead = [(i + k) % len(self.items) for k in range(PREFETCH + 1)]
        self.next = {k: self.next.get(k) or self.pool.submit(load_frame, *self.items[k], read=read_bytes) for k in ahead}
        return self.next.pop(i).result()

    def match(self, move: str, track: str) -> Job:
        seq, f = self.items[self.pos]
        t0 = time.perf_counter()
        scene = self.load(self.pos)
        images = as_bytes(scene["left"]), as_bytes(scene["right"])
        load = ms(t0)
        if f == 0 or self.method != (move, track):  # a new sequence or method: the trackers start again
            self.trackers = (MeshTracker(EVERY), MeshTracker(EVERY)) if track == "on" else None
            self.method = move, track
        t0 = time.perf_counter()
        meshes = match_stereo(*images, ndisp=scene["calib"]["ndisp"], move=move, shrink=SHRINK, trackers=self.trackers)
        match = ms(t0)
        self.pos = (self.pos + 1) % len(self.items)
        mesh = None
        if self.trackers:
            mesh = " / ".join(f"{s}: {'새로 (' + t.info['key'] + ')' if t.info.get('key') else '이어받음'}"
                              for s, t in zip(("L", "R"), self.trackers))
        sides = ("Left", "Right")

        def compose(views, show_mesh):
            rows = [[tile(img, f"Synthesized - {side} eye", source if show_mesh else None)
                     for (img, source), side in zip(views, sides)],
                    [tile(as_bytes(t["image"]), f"Ground truth - {side} eye") for t, side in zip(scene["targets"], sides)]]
            if show_mesh:
                rows.append(input_tiles(images, meshes))
            return grid(rows)

        return Job(("npt", move, track), scene, images, meshes, scene["targets"], compose,
                   dict(name=scene["name"], load=load, match=match, mesh=mesh))


class Middlebury:
    """Every scene, seen from a camera that moves from Left to Right."""

    def __init__(self):
        self.scenes = list_scenes(DATASETS["middlebury"]["root"])
        self.i, self.j, self.scene, self.meshes, self.method = 0, 0, None, None, None

    def match(self, move: str, track: str) -> Job:
        load = match = 0.0
        while self.scene is None:  # the next scene that can be lifted to 3D
            t0 = time.perf_counter()
            scene = load_multiview_scene(self.scenes[self.i])
            load += ms(t0)
            calib = scene["calib"]
            if not np.isfinite(calib["doffs"]):
                self.i = (self.i + 1) % len(self.scenes)
                continue
            self.views = [k for k in range(7) if 0 <= scene["view_t"][k] <= 1]  # 1 .. 5, between the input cameras
            self.photos = [float(scene["view_t"][k]) for k in self.views]
            scene["targets"] = [dict(name=f"view{k}", K=multiview_camera(calib, t)[0],
                                     centre=multiview_camera(calib, t)[1]) for k, t in zip(self.views, self.photos)]
            self.images = to_bytes(scene["left"]), to_bytes(scene["right"])
            self.frames = []  # (t, at a photo): an even movement from Left to Right, without stops
            for p, q in zip(self.photos, self.photos[1:]):
                self.frames += [(p + (q - p) * m / MOVE, m == 0) for m in range(MOVE)]
            self.frames.append((self.photos[-1], True))
            self.scene, self.meshes, self.j = scene, None, 0
        scene, calib = self.scene, self.scene["calib"]
        if self.meshes is None or self.method != move:  # matched once per scene and method
            t0 = time.perf_counter()
            self.meshes = match_stereo(*self.images, ndisp=int(np.ceil(calib["ndisp"] * scene["scale"])), move=move,
                                       shrink=SHRINK)
            self.method, match = move, ms(t0)
        t, stop = self.frames[self.j]
        K, centre = multiview_camera(calib, t)
        k = self.views[int(np.argmin([abs(t - p) for p in self.photos]))]
        label = f"Photo - view{k}" + (" (input)" if k in (self.views[0], self.views[-1]) else "") + \
            ("" if stop else " (closest)")
        photo = scene["views"][k:k + 1]
        self.j += 1
        if self.j == len(self.frames):
            self.i, self.scene = (self.i + 1) % len(self.scenes), None

        images, meshes = self.images, self.meshes

        def compose(views, show_mesh):
            (img, source), = views
            rows = [[tile(img, f"Synthesized - t = {t:.2f}", source if show_mesh else None), tile(to_bytes(photo), label)]]
            if show_mesh:
                rows.append(input_tiles(images, meshes))
            return grid(rows)

        return Job(("middlebury", move, track), scene, self.images, self.meshes, [dict(K=K, centre=centre)], compose,
                   dict(name=f"{scene['name']}  t = {t:.2f}", load=load, match=match,
                        mesh="장면마다 한 번 매칭" if match else None))


SOURCES = {"npt": NeuralPassthrough, "middlebury": Middlebury}


# ---------------- this computer ----------------
def machine() -> dict:
    cpu, ram = platform.processor() or platform.machine(), None
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass

        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
                [(n, ctypes.c_ulonglong) for n in ("total", "free", "page_total", "page_free", "virtual_total",
                                                   "virtual_free", "extended")]
        m = Memory()
        m.length = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            ram = m.total / 2 ** 30
    else:
        try:
            with open("/proc/cpuinfo") as f:
                cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
            with open("/proc/meminfo") as f:
                ram = int(f.readline().split()[1]) / 2 ** 20
        except (OSError, StopIteration):
            pass
    return dict(cpu=cpu, threads=os.cpu_count(), ram=ram, os=f"{platform.system()} {platform.release()}")


# ---------------- the player: matching and drawing in two threads ----------------
class Player:
    """The matching thread matches the next frame while the drawing thread (all OpenGL in it) draws this one: a frame
    takes as long as the slower of both, not their sum. Frames matched with settings that have changed since are
    dropped."""

    def __init__(self):
        self.cond = threading.Condition()
        self.settings = dict(dataset=None, move="point", track="off", fps=30, paused=False, mesh=False)
        self.frame: tuple[int, bytes, dict] | None = None  # id, JPEG, stats
        self.info = dict(machine(), gpu=None)
        self.jobs: queue.Queue[Job | Exception] = queue.Queue(maxsize=1)  # matched at most one frame ahead
        threading.Thread(target=self.match, daemon=True).start()
        threading.Thread(target=self.draw, daemon=True).start()

    def key(self) -> tuple:
        s = self.settings
        return s["dataset"], s["move"], s["track"]

    def set(self, change: dict) -> dict:
        with self.cond:
            s = {**self.settings, **{k: v for k, v in change.items() if k in self.settings}}
            if s["dataset"] not in DATASETS:
                s["dataset"] = None
            if s["move"] not in ("region", "point"):
                s["move"] = "point"
            if s["track"] not in ("off", "on") or (s["dataset"] and not DATASETS[s["dataset"]]["track"]):
                s["track"] = "off"
            s["fps"] = max(0.0, min(float(s["fps"]), 120.0))  # 0 = as fast as possible
            s["paused"], s["mesh"] = bool(s["paused"]), bool(s["mesh"])
            self.settings = s
            self.cond.notify_all()
            return dict(s)

    def wait_frame(self, after: int, timeout: float = 5.0):
        with self.cond:
            self.cond.wait_for(lambda: self.frame and self.frame[0] > after, timeout)
            return self.frame if self.frame and self.frame[0] > after else None

    def match(self):
        sources = {}
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.settings["dataset"] and not self.settings["paused"])
                key = self.key()
            try:
                if key[0] not in sources:
                    sources[key[0]] = SOURCES[key[0]]()
                job = sources[key[0]].match(*key[1:])
            except Exception as e:  # noqa: BLE001 (shown on the page)
                traceback.print_exc()
                job = e
            while True:  # hand it over, unless the settings change in the meantime
                try:
                    self.jobs.put(job, timeout=0.1)
                    break
                except queue.Full:
                    with self.cond:
                        if self.key() != key:
                            break

    def draw(self):
        frame_id, due, last = 0, time.perf_counter(), None
        meshes = renderer = None
        cpu0, wall0 = time.process_time(), time.perf_counter()
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.settings["dataset"] and not self.settings["paused"])
                s = dict(self.settings)
            t0 = time.perf_counter()
            try:
                job = self.jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            wait = ms(t0)
            try:
                if isinstance(job, Exception):
                    raise job
                if job.key != (s["dataset"], s["move"], s["track"]):
                    continue  # matched before the settings changed
                if not self.info["gpu"]:  # the OpenGL context of this thread; an error is shown on the page
                    self.info["gpu"] = _context().info.get("GL_RENDERER")
                t0 = time.perf_counter()
                if job.meshes is not meshes:
                    meshes, renderer = job.meshes, make_renderer(job.scene, job.images, job.meshes)
                views = []
                for t in job.targets:
                    draw_view(renderer, job.scene, t, FILL, wire=s["mesh"])
                    image, source = renderer.read()
                    views.append((to_bytes(image), source.numpy()))
                render = ms(t0)
                t0 = time.perf_counter()
                img = job.compose(views, s["mesh"])
                jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG])[1].tobytes()
                now = time.perf_counter()
                cpu = (time.process_time() - cpu0) / max(now - wall0, 1e-9) / os.cpu_count()
                cpu0, wall0 = time.process_time(), now
                stats = dict(job.stats, render=render, encode=ms(t0), wait=wait, cpu=cpu * 100,
                             interval=(now - last) * 1e3 if last else None, dataset=s["dataset"], move=s["move"],
                             track=s["track"])
                last = now
            except Exception as e:  # noqa: BLE001 (shown on the page)
                traceback.print_exc()
                jpeg, stats, last = b"", dict(error=f"{type(e).__name__}: {e}"), None
                with self.cond:
                    self.settings["paused"] = True
            frame_id += 1
            with self.cond:
                self.frame = frame_id, jpeg, stats
                self.cond.notify_all()
            # the frame rate: wait for the next frame's time, or go on at once if late
            now = time.perf_counter()
            due = max(due + 1 / s["fps"], now) if s["fps"] > 0 else now
            with self.cond:  # a change of the settings cuts the wait short
                changed = self.cond.wait_for(lambda: self.settings != s, max(due - now, 0))
                if changed and self.settings["paused"]:
                    last = None  # the time of the pause is no frame interval


# ---------------- page ----------------
PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>Stereo view synthesis (live)</title>
<style>
  :root { color-scheme: dark; --surface: #191919; --panel: #1f1f1f; --line: #333; --text: #efefef; --text-2: #9c9c9c;
          --match: #338ced; --render: #e76624; }
  html, body { margin: 0; height: 100%; background: #111; color: var(--text); font: 13px system-ui, sans-serif; }
  body { display: flex; }
  main { flex: 1; min-width: 0; display: flex; flex-direction: column; }
  #view { flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center; position: relative; }
  #view img { max-width: 100%; max-height: 100%; }
  #overlay { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
             font-size: 18px; color: var(--text-2); text-align: center; white-space: pre-wrap; }
  #overlay[hidden] { display: none; }
  #caption { padding: 6px 12px; color: var(--text-2); min-height: 18px; }
  aside { width: 380px; flex: none; background: var(--panel); border-left: 1px solid var(--line); padding: 14px;
          overflow-y: auto; display: flex; flex-direction: column; gap: 16px; box-sizing: border-box; }
  h2 { font-size: 12px; font-weight: 600; color: var(--text-2); margin: 0 0 8px; text-transform: none; }
  .row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  button { background: #2a2a2a; color: #ddd; border: 1px solid #444; border-radius: 6px; padding: 5px 11px;
           font: inherit; cursor: pointer; }
  button:hover:not(:disabled) { border-color: #888; }
  button[aria-pressed="true"] { background: #e8e8e8; color: #111; border-color: #e8e8e8; }
  button:disabled { opacity: 0.35; cursor: default; }
  input[type=range] { flex: 1; }
  #fpsval { width: 64px; text-align: right; font-variant-numeric: tabular-nums; }
  .legend { display: flex; gap: 14px; margin-bottom: 6px; color: var(--text); font-variant-numeric: tabular-nums; }
  .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px;
              vertical-align: -1px; }
  #chart-wrap { position: relative; }
  canvas { display: block; width: 100%; height: 200px; }
  #tip { position: absolute; pointer-events: none; background: #2b2b2b; border: 1px solid #444; border-radius: 6px;
         padding: 6px 8px; font-variant-numeric: tabular-nums; white-space: nowrap; }
  #tip[hidden] { display: none; }
  table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
  td { padding: 3px 0; vertical-align: top; }
  td:first-child { color: var(--text-2); width: 42%; }
  td.num { text-align: right; }
  .big { font-size: 22px; font-weight: 600; }
  .note { color: var(--text-2); font-size: 12px; margin-top: 6px; line-height: 1.4; }
</style></head>
<body>
<main>
  <div id="view"><img id="frame" alt=""><div id="overlay">데이터셋을 고르세요</div></div>
  <div id="caption"></div>
</main>
<aside>
  <section><h2>데이터셋</h2><div class="row" id="datasets"></div></section>
  <section><h2>방법</h2>
    <div class="row" style="margin-bottom:6px"><span style="color:var(--text-2);width:64px">매칭 단위</span>
      <button data-key="move" data-value="region">region</button>
      <button data-key="move" data-value="point">point</button></div>
    <div class="row"><span style="color:var(--text-2);width:64px">메시</span>
      <button data-key="track" data-value="off">매 프레임 새로</button>
      <button data-key="track" data-value="on">트래킹</button></div>
  </section>
  <section><h2>표시</h2>
    <div class="row"><button id="meshbtn">삼각형 분할 선</button></div>
    <div class="note">합성 이미지에는 보이는 삼각형의 변을, 아래 줄의 입력 이미지에는 각 카메라의 메시를 그립니다.
      <span style="color:#ffd700">노랑</span> = Left 메시, <span style="color:#00c8ff">하늘</span> = Right 메시.</div>
  </section>
  <section><h2>재생</h2>
    <div class="row"><button id="pause">일시정지</button>
      <input type="range" id="fps" min="1" max="61" step="1"><span id="fpsval"></span></div>
    <div class="note">오른쪽 끝 = 제한 없음. 합성이 목표보다 느리면 가능한 만큼만 나옵니다.</div>
  </section>
  <section><h2>프레임당 합성 시간</h2>
    <div class="legend"><span><i style="background:var(--match)"></i>매칭 <b id="lg-match">–</b></span>
      <span><i style="background:var(--render)"></i>렌더링 <b id="lg-render">–</b></span>
      <span><i style="background:var(--text);height:2px;vertical-align:3px"></i>프레임 간격 <b id="lg-int">–</b></span></div>
    <div id="chart-wrap"><canvas id="chart"></canvas><div id="tip" hidden></div></div>
    <table style="margin-top:10px">
      <tr><td>프레임 간격 (최근 30프레임 평균)</td><td class="num"><span class="big" id="int">–</span></td></tr>
      <tr><td>매칭 + 렌더링 (평균)</td><td class="num" id="avg">–</td></tr>
      <tr><td>실제 fps / 목표</td><td class="num" id="real">–</td></tr>
      <tr><td>합성 외 (로딩 · 화면 구성+JPEG)</td><td class="num" id="extra">–</td></tr>
      <tr><td>렌더링 스레드가 매칭을 기다린 시간</td><td class="num" id="wait">–</td></tr>
      <tr><td>메시</td><td class="num" id="mesh">–</td></tr>
    </table>
    <div class="note">매칭 = 스테레오 매칭 (CPU), 렌더링 = 메시 업로드, 합성, 결과 읽기 (GPU).
      매칭 스레드가 다음 프레임을 매칭하는 동안 렌더링 스레드가 이 프레임을 그리므로, 쌓은 높이(일의 양)보다
      프레임 간격(선)이 짧을 수 있습니다. 간격은 둘 중 느린 쪽과 JPEG 인코딩, 목표 fps로 정해집니다.</div>
  </section>
  <section><h2>이 컴퓨터</h2><table id="machine"></table></section>
</aside>
<script>
const $ = id => document.getElementById(id);
const N = 150;  // frames in the chart
let info = null, settings = null, hist = [], arrivals = [], hover = null, lastId = 0, lastUrl = null;

const post = change => fetch("/api/settings", {method: "POST", body: JSON.stringify(change)})
  .then(r => r.json()).then(s => { settings = s; controls(); });

function controls() {
  const ds = settings.dataset && info.datasets[settings.dataset];
  for (const b of document.querySelectorAll("button[data-key]")) {
    b.setAttribute("aria-pressed", settings[b.dataset.key] === b.dataset.value);
    if (b.dataset.key === "dataset") b.disabled = !info.datasets[b.dataset.value].available;
    else if (b.dataset.key === "track") b.disabled = !ds || (!ds.track && b.dataset.value === "on");
    else b.disabled = !ds;
  }
  $("pause").textContent = settings.paused ? "재생" : "일시정지";
  $("meshbtn").setAttribute("aria-pressed", settings.mesh);
  $("meshbtn").disabled = !ds;
  $("pause").disabled = !ds;
  $("fps").value = settings.fps > 0 ? Math.min(settings.fps, 60) : 61;
  $("fpsval").textContent = settings.fps > 0 ? `${settings.fps} fps` : "제한 없음";
  if (!ds) { $("overlay").hidden = false; $("overlay").textContent = "데이터셋을 고르세요"; }
}

async function frames() {  // one request per frame: the server answers when the next one is ready
  while (true) {
    let r;
    try { r = await fetch(`/api/frame?after=${lastId}`, {cache: "no-store"}); }
    catch { await new Promise(ok => setTimeout(ok, 1000)); continue; }
    if (r.status !== 200) continue;
    lastId = +r.headers.get("X-Frame");
    const stats = JSON.parse(r.headers.get("X-Stats"));
    const blob = await r.blob();
    if (stats.error) {
      $("overlay").hidden = false; $("overlay").textContent = "합성에 실패했습니다\n" + stats.error;
      continue;
    }
    const url = URL.createObjectURL(blob);
    $("frame").src = url;
    if (lastUrl) URL.revokeObjectURL(lastUrl);
    lastUrl = url;
    $("overlay").hidden = true;
    const key = `${stats.dataset}/${stats.move}/${stats.track}`;
    $("caption").textContent = `${stats.name}  ·  ${stats.move}, ${stats.track === "on" ? "트래킹" : "매 프레임 새로"}`;
    hist.push({...stats, key});
    if (hist.length > N) hist.shift();
    arrivals.push(performance.now());
    if (arrivals.length > 31) arrivals.shift();
    numbers(stats);
    draw();
  }
}

const fmt = v => v >= 100 ? v.toFixed(0) : v.toFixed(1);

function numbers(last) {
  const recent = hist.slice(-30);
  const mean = f => recent.reduce((a, h) => a + f(h), 0) / recent.length;
  $("avg").textContent = `${fmt(mean(h => h.match + h.render))} ms`;
  const ints = recent.filter(h => h.interval != null);
  $("int").textContent = ints.length ? `${fmt(ints.reduce((a, h) => a + h.interval, 0) / ints.length)} ms` : "–";
  $("lg-int").textContent = last.interval != null ? `${fmt(last.interval)} ms` : "–";
  $("wait").textContent = `${fmt(mean(h => h.wait))} ms`;
  $("lg-match").textContent = `${fmt(last.match)} ms`;
  $("lg-render").textContent = `${fmt(last.render)} ms`;
  const real = arrivals.length > 1 ? (arrivals.length - 1) * 1000 / (arrivals.at(-1) - arrivals[0]) : 0;
  $("real").textContent = `${real.toFixed(1)} / ${settings.fps > 0 ? settings.fps : "제한 없음"}`;
  $("extra").textContent = `${fmt(mean(h => h.load))} · ${fmt(mean(h => h.encode))} ms`;
  $("mesh").textContent = last.mesh || "매 프레임 새로";
  $("cpu-now").textContent = `${last.cpu.toFixed(0)}%`;
}

function draw() {
  const c = $("chart"), dpr = devicePixelRatio || 1;
  const W = c.clientWidth, H = c.clientHeight;
  if (c.width !== W * dpr) { c.width = W * dpr; c.height = H * dpr; }
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const L = 40, R = 8, T = 8, B = 18, pw = W - L - R, ph = H - T - B;
  const budget = settings.fps > 0 ? 1000 / settings.fps : null;
  const top = Math.max(10, ...hist.map(h => Math.max(h.match + h.render, h.interval || 0)), budget || 0) * 1.1;
  const step = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000].find(s => top / s <= 5) || 5000;
  const ymax = Math.ceil(top / step) * step;
  const x = i => L + (N <= 1 ? 0 : i * pw / (N - 1)), y = v => T + ph - v / ymax * ph;
  g.font = "11px system-ui"; g.fillStyle = css("--text-2"); g.textAlign = "right"; g.textBaseline = "middle";
  for (let v = 0; v <= ymax + 1e-9; v += step) {  // recessive grid
    g.strokeStyle = v === 0 ? "#555" : "#2c2c2c"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(L, Math.round(y(v)) + 0.5); g.lineTo(W - R, Math.round(y(v)) + 0.5); g.stroke();
    g.fillText(`${v}`, L - 6, y(v));
  }
  g.save(); g.translate(10, T + ph / 2); g.rotate(-Math.PI / 2); g.textAlign = "center"; g.fillText("ms", 0, 0);
  g.restore();
  g.textAlign = "left"; g.textBaseline = "top"; g.fillText(`최근 ${N}프레임`, L, H - 14);
  const off = N - hist.length;
  const area = (lo, hi, color) => {
    if (!hist.length) return;
    g.beginPath();
    hist.forEach((h, i) => (i ? g.lineTo : g.moveTo).call(g, x(off + i), y(hi(h))));
    for (let i = hist.length - 1; i >= 0; i--) g.lineTo(x(off + i), y(lo(hist[i])));
    g.closePath(); g.fillStyle = color; g.fill();
  };
  area(h => 0, h => h.match, css("--match"));
  area(h => h.match, h => h.match + h.render, css("--render"));
  if (hist.length) {  // 2px surface gap between the stacked areas
    g.beginPath(); hist.forEach((h, i) => (i ? g.lineTo : g.moveTo).call(g, x(off + i), y(h.match)));
    g.strokeStyle = css("--panel"); g.lineWidth = 2; g.stroke();
  }
  g.beginPath();  // the frame interval
  let pen = false;
  hist.forEach((h, i) => {
    if (h.interval == null) { pen = false; return; }
    (pen ? g.lineTo : g.moveTo).call(g, x(off + i), y(h.interval)); pen = true;
  });
  g.strokeStyle = css("--text"); g.lineWidth = 2; g.lineJoin = "round"; g.stroke();
  if (budget) {
    g.setLineDash([4, 4]); g.strokeStyle = css("--text-2"); g.lineWidth = 1;
    g.beginPath(); g.moveTo(L, y(budget)); g.lineTo(W - R, y(budget)); g.stroke(); g.setLineDash([]);
    g.fillStyle = css("--text"); g.textAlign = "right"; g.textBaseline = "bottom";
    g.fillText(`목표 ${fmt(budget)} ms`, W - R, y(budget) - 2);
  }
  const tip = $("tip");
  if (hover !== null && hist.length) {
    const i = Math.round((hover - L) / pw * (N - 1)) - off;
    if (i >= 0 && i < hist.length) {
      const h = hist[i], px = x(off + i);
      g.strokeStyle = "#888"; g.lineWidth = 1;
      g.beginPath(); g.moveTo(px, T); g.lineTo(px, T + ph); g.stroke();
      tip.hidden = false;
      tip.innerHTML = `${h.name}<br>매칭 ${fmt(h.match)} ms · 렌더링 ${fmt(h.render)} ms` +
        (h.interval != null ? `<br>프레임 간격 ${fmt(h.interval)} ms` : "");
      tip.style.left = `${Math.min(px + 10, W - tip.offsetWidth)}px`; tip.style.top = "4px";
      return;
    }
  }
  tip.hidden = true;
}

$("chart").addEventListener("mousemove", e => { hover = e.offsetX; draw(); });
$("chart").addEventListener("mouseleave", () => { hover = null; draw(); });
$("pause").addEventListener("click", () => post({paused: !settings.paused}));
$("meshbtn").addEventListener("click", () => post({mesh: !settings.mesh}));
$("fps").addEventListener("input", e => {
  const v = +e.target.value;
  $("fpsval").textContent = v > 60 ? "제한 없음" : `${v} fps`;
});
$("fps").addEventListener("change", e => post({fps: +e.target.value > 60 ? 0 : +e.target.value}));
addEventListener("keydown", e => {  // 1 / 2: region / point, t: tracking, m: mesh lines, space: pause
  if (!settings?.dataset || e.target.tagName === "INPUT") return;
  if (e.key === "1" || e.key === "2") post({move: e.key === "1" ? "region" : "point"});
  else if (e.key === "t" && info.datasets[settings.dataset].track) post({track: settings.track === "on" ? "off" : "on"});
  else if (e.key === "m") post({mesh: !settings.mesh});
  else if (e.key === " ") { post({paused: !settings.paused}); e.preventDefault(); }
});
addEventListener("resize", draw);

fetch("/api/info").then(r => r.json()).then(i => {
  info = i; settings = i.settings;
  for (const [name, d] of Object.entries(i.datasets)) {
    const b = document.createElement("button");
    b.dataset.key = "dataset"; b.dataset.value = name; b.textContent = d.label;
    if (!d.available) b.title = "데이터가 없습니다 (README의 데이터 다운로드 참고)";
    $("datasets").append(b);
  }
  for (const b of document.querySelectorAll("button[data-key]"))
    b.addEventListener("click", () => post({[b.dataset.key]: b.dataset.value}));
  const m = i.machine;
  $("machine").innerHTML = [["CPU", m.cpu], ["논리 코어", m.threads], ["메모리", m.ram ? `${m.ram.toFixed(0)} GB` : "?"],
    ["GPU", m.gpu || "(첫 프레임 뒤에 표시)"], ["OS", m.os], ["CPU 사용률 (이 프로세스)", "<span id=cpu-now>–</span>"]]
    .map(([k, v]) => `<tr><td>${k}</td><td class="num">${v}</td></tr>`).join("");
  controls(); draw(); frames();
  if (!m.gpu) setTimeout(() => fetch("/api/info").then(r => r.json()).then(j => {
    if (j.machine.gpu) $("machine").rows[3].cells[1].textContent = j.machine.gpu;
  }), 5000);
});
</script></body></html>
"""


class Handler(http.server.BaseHTTPRequestHandler):
    player: Player

    def log_message(self, *args):  # one request per frame
        pass

    def send(self, body: bytes, kind: str, headers: dict | None = None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        if url.path == "/":
            self.send(PAGE.encode(), "text/html; charset=utf-8")
        elif url.path == "/api/info":
            p = self.player
            body = dict(machine=p.info, settings=p.settings,
                        datasets={d: dict(label=i["label"], track=i["track"], available=available(d))
                                  for d, i in DATASETS.items()})
            self.send(json.dumps(body).encode(), "application/json")
        elif url.path == "/api/frame":
            after = int(urllib.parse.parse_qs(url.query).get("after", ["0"])[0])
            frame = self.player.wait_frame(after)
            if frame is None:
                self.send_response(204)
                self.end_headers()
                return
            i, jpeg, stats = frame
            self.send(jpeg, "image/jpeg", {"X-Frame": str(i), "X-Stats": json.dumps(stats)})  # ASCII: Korean escaped
        else:
            self.send_error(404)

    def do_POST(self):
        if urllib.parse.urlsplit(self.path).path != "/api/settings":
            self.send_error(404)
            return
        change = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if change.get("dataset") and not available(change["dataset"]):
            change.pop("dataset")
        self.send(json.dumps(self.player.set(change)).encode(), "application/json")


_available: dict[str, bool] = {}


def available(dataset: str) -> bool:
    if dataset not in _available:
        root = DATASETS[dataset]["root"] if dataset in DATASETS else ""
        _available[dataset] = bool(root) and bool(list_sequences(root) if dataset == "npt" else list_scenes(root))
    return _available[dataset]


def main():
    Handler.player = Player()
    with http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
        print(f"http://localhost:{PORT}  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
