#!/usr/bin/env python3
"""ROS 2 Jazzy on-demand MJPEG over HTTP camera preview server for IQ9.

Subscribes on-demand to live ROS 2 camera topics (zero idle CPU/DDS load):
  - mid   : /mid_camera/color/image_raw
  - left  : /left_camera/color/image_raw
  - right : /right_camera/color/image_raw

Open http://<IQ9_IP>:8090 in a browser to view the live feed.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image as ROSImage
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

TOPICS = {
    "mid": "/mid_camera/color/image_raw",
    "left": "/left_camera/color/image_raw",
    "right": "/right_camera/color/image_raw",
}

HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Pi0.5 · IQ9 视觉控制台</title>
<style>
  :root {
    --bg: #0b0e14;
    --surface: #131823;
    --surface-2: #1b2232;
    --border: rgba(255, 255, 255, 0.08);
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #2f81f7;
    --accent-glow: rgba(47, 129, 247, 0.35);
    --green: #3fb950;
    --warn: #d29922;
    --danger: #f85149;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    min-height: 100vh;
    background: radial-gradient(1200px 600px at 50% -10%, #172033 0%, var(--bg) 60%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    display: flex;
    flex-direction: column;
  }
  header {
    position: sticky;
    top: 0;
    z-index: 20;
    width: 100%;
    padding: 12px 20px;
    background: rgba(19, 24, 35, 0.86);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    display: flex;
    gap: 12px;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-title { font-size: 15px; font-weight: 600; letter-spacing: 0.2px; }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    color: #7ee787;
    background: rgba(63, 185, 80, 0.12);
    border: 1px solid rgba(63, 185, 80, 0.3);
  }
  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 8px var(--green);
    animation: pulse 1.8s infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.85); }
  }
  .controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .seg {
    display: inline-flex;
    background: var(--bg);
    padding: 3px;
    border-radius: 10px;
    border: 1px solid var(--border);
    gap: 2px;
  }
  button, a.btn {
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 7px 13px;
    border-radius: 8px;
    cursor: pointer;
    text-decoration: none;
    font-size: 13px;
    font-weight: 500;
    transition: all 0.15s ease;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .seg button {
    background: transparent;
    border-color: transparent;
    padding: 6px 12px;
    border-radius: 7px;
    color: var(--muted);
  }
  .seg button:hover { color: var(--text); }
  .seg button.active {
    background: var(--accent);
    color: #fff;
    box-shadow: 0 2px 10px var(--accent-glow);
  }
  button:hover:not(:disabled), a.btn:hover {
    border-color: rgba(255, 255, 255, 0.22);
    transform: translateY(-1px);
  }
  button.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.warn {
    background: rgba(210, 153, 34, 0.16);
    border-color: rgba(210, 153, 34, 0.45);
    color: #f0c95c;
  }
  button.warn:hover:not(:disabled) { background: rgba(210, 153, 34, 0.28); }
  button.danger {
    background: rgba(248, 81, 73, 0.18);
    border-color: rgba(248, 81, 73, 0.5);
    color: #ff7b72;
  }
  button.danger:hover:not(:disabled) { background: rgba(248, 81, 73, 0.32); }
  button:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
  .telemetry {
    width: 100%;
    padding: 8px 20px;
    background: rgba(11, 14, 20, 0.65);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 12px;
    color: var(--muted);
  }
  .telem-items { display: flex; gap: 16px; flex-wrap: wrap; }
  .telem-item strong { color: var(--text); font-weight: 600; }
  .status { font-size: 13px; color: #79c0ff; min-height: 18px; }
  main.stage {
    flex: 1;
    width: 100%;
    max-width: 1560px;
    margin: 0 auto;
    padding: 18px 20px 28px;
  }
  .grid-wrap {
    display: grid;
    gap: 16px;
    justify-content: center;
    grid-template-columns: minmax(0, 960px);
  }
  .grid-wrap.all-mode { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  @media (max-width: 1080px) {
    .grid-wrap.all-mode { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 680px) {
    .grid-wrap.all-mode { grid-template-columns: 1fr; }
  }
  .cam-box {
    position: relative;
    background: #05070b;
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    aspect-ratio: 4 / 3;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
  }
  .cam-box img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
    background: #05070b;
  }
  .cam-hud {
    position: absolute;
    top: 10px;
    left: 10px;
    right: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    pointer-events: none;
  }
  .cam-label, .cam-fps {
    background: rgba(11, 14, 20, 0.72);
    backdrop-filter: blur(6px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    padding: 3px 9px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 500;
  }
  .cam-fps { color: #7ee787; font-variant-numeric: tabular-nums; }
  .cam-fs {
    pointer-events: auto;
    position: absolute;
    right: 10px;
    bottom: 10px;
    padding: 4px 8px;
    font-size: 12px;
    border-radius: 6px;
    background: rgba(11, 14, 20, 0.72);
    border: 1px solid rgba(255, 255, 255, 0.15);
    color: var(--text);
  }
  .overlay { position: absolute; inset: 0; pointer-events: none; display: none; }
  .overlay.on { display: block; }
  .overlay::before {
    content: ""; position: absolute; inset: 0;
    background:
      linear-gradient(to right, transparent 33.2%, rgba(0,255,140,0.4) 33.3%, transparent 33.5%, transparent 66.5%, rgba(0,255,140,0.4) 66.6%, transparent 66.8%),
      linear-gradient(to bottom, transparent 33.2%, rgba(0,255,140,0.4) 33.3%, transparent 33.5%, transparent 66.5%, rgba(0,255,140,0.4) 66.6%, transparent 66.8%);
  }
  .crosshair { position: absolute; left: 50%; top: 50%; width: 24px; height: 24px; transform: translate(-50%, -50%); }
  .crosshair::before, .crosshair::after { content: ""; position: absolute; background: rgba(255, 70, 70, 0.85); }
  .crosshair::before { left: 11px; top: 0; width: 2px; height: 24px; }
  .crosshair::after { top: 11px; left: 0; height: 2px; width: 24px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="brand-title">Pi0.5 · IQ9 视觉控制台</span>
    <span class="pill"><span class="dot"></span>MJPEG · HTTP</span>
  </div>
  <div class="controls">
    <div class="seg">
      <button id="btn-mid" class="active" onclick="setMode('mid')">前视 (mid)</button>
      <button id="btn-left" onclick="setMode('left')">左腕 (left)</button>
      <button id="btn-right" onclick="setMode('right')">右腕 (right)</button>
      <button id="btn-all" onclick="setMode('all')">三路并排</button>
    </div>
    <button id="btn-grid" onclick="toggleGrid()">九宫格/十字</button>
    <a id="snap-link" class="btn" href="/snap/mid" download="mid.jpg">保存当前帧</a>
    <button id="btn-stop" class="warn" onclick="callApi('/api/stop', '正在停止推理...')">停止推理</button>
    <button id="btn-home" class="danger" onclick="callApi('/api/stop_and_home', '正在停止并归零位...')">停止并归零位</button>
  </div>
</header>
<div class="telemetry">
  <div class="telem-items">
    <span class="telem-item">前视 mid: <strong id="fps-mid">--</strong> fps</span>
    <span class="telem-item">左腕 left: <strong id="fps-left">--</strong> fps</span>
    <span class="telem-item">右腕 right: <strong id="fps-right">--</strong> fps</span>
  </div>
  <span id="ctrl-status" class="status">就绪</span>
</div>
<main class="stage">
  <div id="grid-wrap" class="grid-wrap"></div>
</main>
<script>
  let mode = 'mid';
  let showGrid = false;
  const CAM_NAMES = { mid: '前视 · mid', left: '左腕 · left', right: '右腕 · right' };
  function clearStreams() {
    document.querySelectorAll('#grid-wrap img').forEach(img => {
      try { img.src = ''; } catch (e) {}
    });
  }
  function toggleFs(btn) {
    const box = btn.closest('.cam-box');
    if (!document.fullscreenElement) {
      box.requestFullscreen?.();
    } else {
      document.exitFullscreen?.();
    }
  }
  function render() {
    clearStreams();
    const wrap = document.getElementById('grid-wrap');
    wrap.classList.toggle('all-mode', mode === 'all');
    const cams = mode === 'all' ? ['mid', 'left', 'right'] : [mode];
    wrap.innerHTML = cams.map(c => `
      <div class="cam-box">
        <img src="/stream/${c}?t=${Date.now()}" alt="${c}" />
        <div class="cam-hud">
          <span class="cam-label">${CAM_NAMES[c]}</span>
          <span class="cam-fps" id="card-fps-${c}">-- fps</span>
        </div>
        <button class="cam-fs" type="button" onclick="toggleFs(this)">全屏</button>
        <div class="overlay ${showGrid ? 'on' : ''}"><div class="crosshair"></div></div>
      </div>
    `).join('');
    ['mid', 'left', 'right', 'all'].forEach(m => {
      document.getElementById('btn-' + m).classList.toggle('active', m === mode);
    });
    const snapCam = mode === 'all' ? 'mid' : mode;
    const link = document.getElementById('snap-link');
    link.href = '/snap/' + snapCam;
    link.download = snapCam + '.jpg';
  }
  function setMode(m) { mode = m; render(); }
  function toggleGrid() {
    showGrid = !showGrid;
    document.getElementById('btn-grid').classList.toggle('active', showGrid);
    document.querySelectorAll('.overlay').forEach(el => el.classList.toggle('on', showGrid));
  }
  async function pollStatus() {
    try {
      const res = await fetch('/api/status', { cache: 'no-store' });
      const data = await res.json();
      if (data && data.cameras) {
        ['mid', 'left', 'right'].forEach(c => {
          const info = data.cameras[c];
          if (!info) return;
          const val = Number(info.fps || 0).toFixed(1);
          const tEl = document.getElementById('fps-' + c);
          if (tEl) tEl.textContent = val;
          const cEl = document.getElementById('card-fps-' + c);
          if (cEl) cEl.textContent = val + ' fps';
        });
      }
    } catch (e) {}
  }
  async function callApi(url, pendingMsg) {
    const st = document.getElementById('ctrl-status');
    const b1 = document.getElementById('btn-stop');
    const b2 = document.getElementById('btn-home');
    b1.disabled = true; b2.disabled = true;
    st.textContent = pendingMsg;
    try {
      const res = await fetch(url, { method: 'POST' });
      const data = await res.json();
      st.textContent = data.message || (data.ok ? '操作完成' : '操作失败');
    } catch (e) {
      st.textContent = '请求失败: ' + e;
    } finally {
      b1.disabled = false; b2.disabled = false;
    }
  }
  render();
  pollStatus();
  setInterval(pollStatus, 2000);
</script>
</body>
</html>
"""


class MjpegFrameStore:
    """On-demand JPEG encoder/store: subscribes to camera topics only when clients are active."""

    def __init__(self, node: Node, quality: int = 80, target_fps: float = 15.0) -> None:
        self._node = node
        self.quality = int(quality)
        self._min_dt = 1.0 / max(target_fps, 1.0)
        self._lock = threading.Lock()
        self._frames: Dict[str, Optional[bytes]] = {k: None for k in TOPICS}
        self._seq: Dict[str, int] = {k: 0 for k in TOPICS}
        self._ts: Dict[str, deque] = {k: deque(maxlen=30) for k in TOPICS}
        self._last_enc: Dict[str, float] = {k: 0.0 for k in TOPICS}
        self._clients: Dict[str, Set[int]] = {k: set() for k in TOPICS}
        self._wakeup_until: Dict[str, float] = {k: 0.0 for k in TOPICS}
        self._next_cid = 1
        self._sub_lock = threading.Lock()
        self._subs: Dict[str, Optional[object]] = {k: None for k in TOPICS}
        node.create_timer(0.5, self._reconcile_subs)

    def needs_stream(self, cam: str) -> bool:
        now = time.monotonic()
        with self._lock:
            return len(self._clients[cam]) > 0 or now < self._wakeup_until[cam]

    def ensure_subscribed(self, cam: str) -> None:
        with self._sub_lock:
            if self._subs[cam] is None:
                self._subs[cam] = self._node.create_subscription(
                    ROSImage, TOPICS[cam], lambda msg, c=cam: self.update(c, msg), 1
                )

    def _reconcile_subs(self) -> None:
        for cam in TOPICS:
            need = self.needs_stream(cam)
            with self._sub_lock:
                sub = self._subs[cam]
                if need and sub is None:
                    self._subs[cam] = self._node.create_subscription(
                        ROSImage, TOPICS[cam], lambda msg, c=cam: self.update(c, msg), 1
                    )
                elif not need and sub is not None:
                    self._subs[cam] = None
                    try:
                        self._node.destroy_subscription(sub)
                    except Exception:
                        pass

    def register_client(self, cam: str) -> int:
        with self._lock:
            cid = self._next_cid
            self._next_cid += 1
            self._clients[cam].add(cid)
        self.ensure_subscribed(cam)
        return cid

    def unregister_client(self, cam: str, cid: int) -> None:
        with self._lock:
            self._clients[cam].discard(cid)

    def request_wakeup(self, cam: str, duration_s: float = 3.0) -> None:
        with self._lock:
            self._wakeup_until[cam] = max(self._wakeup_until[cam], time.monotonic() + duration_s)
        self.ensure_subscribed(cam)

    def update(self, cam: str, msg: ROSImage) -> None:
        if not self.needs_stream(cam):
            return
        now = time.monotonic()
        if now - self._last_enc[cam] < self._min_dt:
            return
        if msg.height <= 0 or msg.width <= 0:
            return
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        expected = msg.height * msg.width * 3
        if arr.size < expected:
            return
        img = arr[:expected].reshape((msg.height, msg.width, 3))
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else img
        ok, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
        if not ok:
            return
        self._last_enc[cam] = now
        with self._lock:
            self._frames[cam] = jpg.tobytes()
            self._seq[cam] += 1
            self._ts[cam].append(now)

    def get(self, cam: str) -> Tuple[Optional[bytes], int]:
        with self._lock:
            return self._frames.get(cam), self._seq.get(cam, 0)

    def get_status(self) -> dict:
        with self._lock:
            cams = {}
            for cam, topic in TOPICS.items():
                ts = self._ts[cam]
                fps = 0.0
                if len(ts) >= 2:
                    dt = ts[-1] - ts[0]
                    if dt > 0:
                        fps = round((len(ts) - 1) / dt, 1)
                cams[cam] = {
                    "topic": topic,
                    "frames": self._seq[cam],
                    "fps": fps,
                    "active_clients": len(self._clients[cam]),
                }
        return {"ok": True, "encoder": "MJPEG over HTTP", "cameras": cams}


class RobotControlBridge:
    """Bridges :8090 web buttons to client stop signals and smooth arm homing."""

    def __init__(self, node: Node) -> None:
        self.node = node
        self._fb_lock = threading.Lock()
        self._busy = threading.Lock()
        self._left_fb: Optional[np.ndarray] = None
        self._right_fb: Optional[np.ndarray] = None

        node.create_subscription(JointState, "/left_joint_states_feedback", self._cb_left, 1)
        node.create_subscription(JointState, "/right_joint_states_feedback", self._cb_right, 1)
        self.pub_left = node.create_publisher(JointState, "/left_joint_states", 1)
        self.pub_right = node.create_publisher(JointState, "/right_joint_states", 1)
        self.cli_enable = node.create_client(Trigger, "/piper/enable")

    def _cb_left(self, msg: JointState) -> None:
        if len(msg.position) >= 7:
            with self._fb_lock:
                self._left_fb = np.asarray(msg.position[:7], dtype=np.float64)

    def _cb_right(self, msg: JointState) -> None:
        if len(msg.position) >= 7:
            with self._fb_lock:
                self._right_fb = np.asarray(msg.position[:7], dtype=np.float64)

    @staticmethod
    def _client_running() -> bool:
        r = subprocess.run(["pgrep", "-f", "[p]i05_(ros2|ws)_client.py"], capture_output=True)
        return r.returncode == 0

    def stop_client(self) -> Tuple[bool, str]:
        if not self._client_running():
            return True, "当前无推理客户端在运行"
        subprocess.run(["pkill", "-INT", "-f", "[p]i05_(ros2|ws)_client.py"], check=False)
        return True, "已发送停止信号给推理客户端（将自动回零位）"

    def _publish_pair(self, left7: List[float], right7: List[float]) -> None:
        now = self.node.get_clock().now().to_msg()
        ml = JointState()
        ml.header.stamp = now
        ml.name = [f"left_joint{i}" for i in range(1, 8)]
        ml.position = [float(x) for x in left7]
        self.pub_left.publish(ml)

        mr = JointState()
        mr.header.stamp = now
        mr.name = [f"right_joint{i}" for i in range(1, 8)]
        mr.position = [float(x) for x in right7]
        self.pub_right.publish(mr)

    def stop_and_home(self, duration_s: float = 2.5, gripper: float = 0.0) -> Tuple[bool, str]:
        if not self._busy.acquire(blocking=False):
            return False, "正在执行归零位，请稍候..."
        try:
            if self._client_running():
                subprocess.run(["pkill", "-INT", "-f", "[p]i05_(ros2|ws)_client.py"], check=False)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and self._client_running():
                    time.sleep(0.1)
                if self._client_running():
                    subprocess.run(["pkill", "-TERM", "-f", "[p]i05_(ros2|ws)_client.py"], check=False)
                    time.sleep(0.5)

            with self._fb_lock:
                lfb = None if self._left_fb is None else self._left_fb.copy()
                rfb = None if self._right_fb is None else self._right_fb.copy()
            if lfb is None or rfb is None:
                return False, "未收到机械臂关节反馈，无法回零"

            if self.cli_enable.wait_for_service(timeout_sec=1.0):
                fut = self.cli_enable.call_async(Trigger.Request())
                en_dl = time.monotonic() + 2.0
                while not fut.done() and time.monotonic() < en_dl:
                    time.sleep(0.05)

            target = np.array([0.0] * 6 + [gripper] + [0.0] * 6 + [gripper], dtype=np.float64)
            start = np.concatenate([lfb, rfb]).astype(np.float64)
            hz = 50.0
            steps = max(4, int(round(max(duration_s, 0.2) * hz)))
            dt = 1.0 / hz
            next_tick = time.monotonic()
            for i in range(1, steps + 1):
                a = i / float(steps)
                s = a * a * a * (10.0 - 15.0 * a + 6.0 * a * a)
                vec = start + (target - start) * s
                self._publish_pair(vec[:7].tolist(), vec[7:14].tolist())
                next_tick += dt
                rest = next_tick - time.monotonic()
                if rest > 0:
                    time.sleep(rest)
            for _ in range(15):
                self._publish_pair(target[:7].tolist(), target[7:14].tolist())
                time.sleep(dt)
            return True, "已停止推理并平滑回到零位"
        finally:
            self._busy.release()


def make_handler(store: MjpegFrameStore, ctrl: RobotControlBridge):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/stop":
                ok, msg = ctrl.stop_client()
                self._send_json(200 if ok else 500, {"ok": ok, "message": msg})
                return
            if path == "/api/stop_and_home":
                ok, msg = ctrl.stop_and_home()
                self._send_json(200 if ok else 500, {"ok": ok, "message": msg})
                return
            self._send_json(404, {"ok": False, "message": "not found"})

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/" or path == "/index.html":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/status":
                self._send_json(200, store.get_status())
                return

            if path.startswith("/snap/"):
                cam = path[len("/snap/"):]
                if cam not in TOPICS:
                    self.send_error(404, "unknown camera")
                    return
                store.request_wakeup(cam, 3.0)
                _, prev_seq = store.get(cam)
                jpg = None
                dl = time.monotonic() + 3.0
                while time.monotonic() < dl and rclpy.ok():
                    cur_jpg, cur_seq = store.get(cam)
                    if cur_jpg is not None and (cur_seq != prev_seq or prev_seq == 0):
                        jpg = cur_jpg
                        break
                    time.sleep(0.03)
                if jpg is None:
                    jpg, _ = store.get(cam)
                if jpg is None:
                    self.send_error(503, "no frame yet")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path.startswith("/stream/"):
                cam = path[len("/stream/"):]
                if cam not in TOPICS:
                    self.send_error(404, "unknown camera")
                    return
                cid = store.register_client(cam)
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last_seq = -1
                try:
                    while rclpy.ok():
                        jpg, seq = store.get(cam)
                        if jpg is not None and seq != last_seq:
                            last_seq = seq
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ")
                            self.wfile.write(str(len(jpg)).encode("ascii"))
                            self.wfile.write(b"\r\n\r\n")
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        else:
                            time.sleep(0.02)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    store.unregister_client(cam, cid)
                return

            self.send_error(404, "not found")

    return Handler


class ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(description="ROS 2 Jazzy MJPEG over HTTP preview server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--quality", type=int, default=80)
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    signal.signal(signal.SIGINT, lambda *_: os._exit(0))
    node = Node("cam_preview_ros2_server")
    store = MjpegFrameStore(node, quality=args.quality, target_fps=15.0)
    ctrl = RobotControlBridge(node)

    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    spin_t = threading.Thread(target=executor.spin, daemon=True)
    spin_t.start()

    server = ReuseThreadingHTTPServer((args.host, args.port), make_handler(store, ctrl))
    server.daemon_threads = True
    node.get_logger().info(f"MJPEG over HTTP preview server listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
