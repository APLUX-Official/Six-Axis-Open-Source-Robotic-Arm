#!/usr/bin/env python3
"""ROS 2 Jazzy QIR SDK (qrb_ros_video) H.264 camera preview server for IQ9.

Subscribes to hardware-encoded H.264 CompressedImage topics from qrb_ros::video::Encoder:
  - mid   : /preview/mid/h264
  - left  : /preview/left/h264
  - right : /preview/right/h264

Remuxes the hardware H.264 Annex-B stream to Fragmented MP4 (-c:v copy, zero re-encoding)
for native HTML5 <video> playback at http://<IQ9_IP>:8090.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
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
from sensor_msgs.msg import CompressedImage, JointState
from sensor_msgs.msg import Image as ROSImage
from std_srvs.srv import Trigger

RAW_TOPICS = {
    "mid": "/mid_camera/color/image_raw",
    "left": "/left_camera/color/image_raw",
    "right": "/right_camera/color/image_raw",
}

NV12_TOPICS = {
    "mid": "/preview/mid/nv12",
    "left": "/preview/left/nv12",
    "right": "/preview/right/nv12",
}

TOPICS = {
    "mid": "/preview/mid/h264",
    "left": "/preview/left/h264",
    "right": "/preview/right/h264",
}

START_CODE_4 = b"\x00\x00\x00\x01"
FFMPEG_BIN = "/usr/bin/ffmpeg"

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
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand-title {
    font-size: 15px;
    font-weight: 600;
    letter-spacing: 0.2px;
  }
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
  .controls {
    display: flex;
    gap: 10px;
    align-items: center;
    flex-wrap: wrap;
  }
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
  button.active {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }
  button.warn {
    background: rgba(210, 153, 34, 0.16);
    border-color: rgba(210, 153, 34, 0.45);
    color: #f0c95c;
  }
  button.warn:hover:not(:disabled) {
    background: rgba(210, 153, 34, 0.28);
  }
  button.danger {
    background: rgba(248, 81, 73, 0.18);
    border-color: rgba(248, 81, 73, 0.5);
    color: #ff7b72;
  }
  button.danger:hover:not(:disabled) {
    background: rgba(248, 81, 73, 0.32);
  }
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
  .grid-wrap.all-mode {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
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
  .cam-box video {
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
    <span class="pill"><span class="dot"></span>qrb_ros_video · H.264</span>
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
  let retryTimers = [];
  const CAM_NAMES = { mid: '前视 · mid', left: '左腕 · left', right: '右腕 · right' };
  function clearVideos() {
    retryTimers.forEach(t => clearTimeout(t));
    retryTimers = [];
    document.querySelectorAll('#grid-wrap video').forEach(v => {
      try {
        v.pause();
        v.removeAttribute('src');
        v.load();
      } catch (e) {}
    });
  }
  function attachWatchdog(v, cam, attempt) {
    if (attempt >= 5) return;
    let settled = false;
    const onReady = () => { settled = true; };
    v.addEventListener('loadeddata', onReady, { once: true });
    v.addEventListener('playing', onReady, { once: true });
    v.addEventListener('error', () => {
      if (!v.isConnected) return;
      const t = setTimeout(() => {
        if (!v.isConnected) return;
        v.src = `/video/${cam}.mp4?t=${Date.now()}`;
        attachWatchdog(v, cam, attempt + 1);
      }, 400);
      retryTimers.push(t);
    }, { once: true });
    const t = setTimeout(() => {
      if (settled || !v.isConnected) return;
      if (v.videoWidth === 0 || v.readyState < 2) {
        v.src = `/video/${cam}.mp4?t=${Date.now()}`;
        attachWatchdog(v, cam, attempt + 1);
      }
    }, 3500);
    retryTimers.push(t);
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
    clearVideos();
    const wrap = document.getElementById('grid-wrap');
    wrap.classList.toggle('all-mode', mode === 'all');
    const cams = mode === 'all' ? ['mid', 'left', 'right'] : [mode];
    wrap.innerHTML = cams.map(c => `
      <div class="cam-box">
        <video data-cam="${c}" src="/video/${c}.mp4?t=${Date.now()}" autoplay muted playsinline></video>
        <div class="cam-hud">
          <span class="cam-label">${CAM_NAMES[c]}</span>
          <span class="cam-fps" id="card-fps-${c}">-- fps</span>
        </div>
        <button class="cam-fs" type="button" onclick="toggleFs(this)">全屏</button>
        <div class="overlay ${showGrid ? 'on' : ''}"><div class="crosshair"></div></div>
      </div>
    `).join('');
    wrap.querySelectorAll('video').forEach(v => attachWatchdog(v, v.dataset.cam, 0));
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
  setInterval(() => {
    document.querySelectorAll('#grid-wrap video').forEach(v => {
      try {
        if (v.readyState >= 2 && v.buffered && v.buffered.length > 0) {
          const end = v.buffered.end(v.buffered.length - 1);
          if (end - v.currentTime > 0.45) {
            v.currentTime = Math.max(0, end - 0.1);
          }
        }
      } catch (e) {}
    });
  }, 500);
</script>
</body>
</html>
"""


def _iter_annexb_nals(data: bytes) -> List[bytes]:
    """Split an Annex-B H.264 byte buffer into raw NAL payloads (without start codes)."""
    n = len(data)
    starts: List[Tuple[int, int]] = []
    i = 0
    while i < n - 3:
        if data[i] == 0 and data[i + 1] == 0:
            if data[i + 2] == 1:
                starts.append((i, i + 3))
                i += 3
                continue
            if i < n - 3 and data[i + 2] == 0 and data[i + 3] == 1:
                starts.append((i, i + 4))
                i += 4
                continue
        i += 1
    if not starts:
        return [data] if data else []
    nals: List[bytes] = []
    for idx, (_, payload_start) in enumerate(starts):
        end = starts[idx + 1][0] if idx + 1 < len(starts) else n
        if payload_start < end:
            nals.append(data[payload_start:end])
    return nals


def _packet_has_sps_pps(packet: bytes) -> bool:
    for nal in _iter_annexb_nals(packet):
        if nal and (nal[0] & 0x1F) in (7, 8):
            return True
    return False


class H264StreamStore:
    """Stores per-camera hardware H.264 SPS/PPS, latest IDR GOP, and client queues."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sps: Dict[str, Optional[bytes]] = {k: None for k in TOPICS}
        self._pps: Dict[str, Optional[bytes]] = {k: None for k in TOPICS}
        self._gop: Dict[str, List[bytes]] = {k: [] for k in TOPICS}
        self._idr_pkt: Dict[str, Optional[bytes]] = {k: None for k in TOPICS}
        self._frames: Dict[str, int] = {k: 0 for k in TOPICS}
        self._ts: Dict[str, deque] = {k: deque(maxlen=30) for k in TOPICS}
        self._subs: Dict[str, Set[queue.Queue]] = {k: set() for k in TOPICS}
        self._wakeup_until: Dict[str, float] = {k: 0.0 for k in TOPICS}
        self._last_active: Dict[str, float] = {k: 0.0 for k in TOPICS}

    def request_wakeup(self, cam: str, duration_s: float = 3.0) -> None:
        with self._lock:
            self._wakeup_until[cam] = max(self._wakeup_until[cam], time.monotonic() + duration_s)

    def needs_stream(self, cam: str) -> bool:
        now = time.monotonic()
        with self._lock:
            return len(self._subs[cam]) > 0 or now < self._wakeup_until[cam]

    def update(self, cam: str, msg: CompressedImage) -> None:
        pkt = bytes(msg.data)
        if not pkt:
            return
        nals = _iter_annexb_nals(pkt)
        has_idr = False
        new_sps: Optional[bytes] = None
        new_pps: Optional[bytes] = None
        for nal in nals:
            if not nal:
                continue
            nal_type = nal[0] & 0x1F
            if nal_type == 7:
                new_sps = START_CODE_4 + nal
            elif nal_type == 8:
                new_pps = START_CODE_4 + nal
            elif nal_type == 5:
                has_idr = True

        now = time.monotonic()
        with self._lock:
            self._last_active[cam] = now
            if new_sps is not None:
                self._sps[cam] = new_sps
            if new_pps is not None:
                self._pps[cam] = new_pps
            if has_idr:
                self._gop[cam] = [pkt]
                self._idr_pkt[cam] = pkt
            elif self._gop[cam]:
                if len(self._gop[cam]) < 120:
                    self._gop[cam].append(pkt)
            self._frames[cam] += 1
            self._ts[cam].append(now)
            subs = list(self._subs[cam])

        for q in subs:
            if q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
            try:
                q.put_nowait(pkt)
            except queue.Full:
                pass

    def subscribe(self, cam: str) -> Tuple[Optional[bytes], Optional[bytes], List[bytes], queue.Queue]:
        q: queue.Queue = queue.Queue(maxsize=60)
        now = time.monotonic()
        with self._lock:
            if not self._subs[cam] and (now - self._last_active[cam]) > 2.0:
                self._gop[cam] = []
            sps = self._sps[cam]
            pps = self._pps[cam]
            gop = list(self._gop[cam])
            self._subs[cam].add(q)
        return sps, pps, gop, q

    def unsubscribe(self, cam: str, q: queue.Queue) -> None:
        with self._lock:
            self._subs[cam].discard(q)
            if not self._subs[cam]:
                self._last_active[cam] = time.monotonic()

    def get_snapshot_annexb(self, cam: str) -> Optional[bytes]:
        with self._lock:
            sps = self._sps[cam]
            pps = self._pps[cam]
            idr = self._idr_pkt[cam]
        if idr is None:
            return None
        if _packet_has_sps_pps(idr):
            return idr
        if sps is not None and pps is not None:
            return sps + pps + idr
        return idr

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
                    "frames": self._frames[cam],
                    "fps": fps,
                    "active_clients": len(self._subs[cam]),
                    "has_sps": self._sps[cam] is not None,
                    "has_pps": self._pps[cam] is not None,
                    "has_idr": self._idr_pkt[cam] is not None,
                    "gop_len": len(self._gop[cam]),
                }
        return {"ok": True, "encoder": "qrb_ros_video (H.264 V4L2)", "cameras": cams}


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


def _wait_initial_gop(
    store: H264StreamStore, feeder: "Nv12Feeder", cam: str, timeout_s: float = 10.0
) -> Tuple[Optional[bytes], Optional[bytes], List[bytes], queue.Queue]:
    store.request_wakeup(cam, timeout_s + 1.0)
    feeder.ensure_subscribed(cam)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and rclpy.ok():
        sps, pps, gop, q = store.subscribe(cam)
        if gop and ((sps is not None and pps is not None) or _packet_has_sps_pps(gop[0])):
            return sps, pps, gop, q
        store.unsubscribe(cam, q)
        time.sleep(0.05)
    return store.subscribe(cam)


def make_handler(store: H264StreamStore, nv12_feeder: "Nv12Feeder", ctrl: RobotControlBridge):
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
                store.request_wakeup(cam, 5.0)
                nv12_feeder.ensure_subscribed(cam)
                annexb = store.get_snapshot_annexb(cam)
                if annexb is None:
                    dl = time.monotonic() + 4.0
                    while time.monotonic() < dl and annexb is None and rclpy.ok():
                        time.sleep(0.05)
                        annexb = store.get_snapshot_annexb(cam)
                if annexb is None:
                    self.send_error(503, "no IDR frame yet")
                    return
                res = subprocess.run(
                    [
                        FFMPEG_BIN,
                        "-loglevel",
                        "error",
                        "-f",
                        "h264",
                        "-i",
                        "pipe:0",
                        "-frames:v",
                        "1",
                        "-f",
                        "image2",
                        "-vcodec",
                        "mjpeg",
                        "pipe:1",
                    ],
                    input=annexb,
                    capture_output=True,
                    timeout=5.0,
                )
                if res.returncode != 0 or not res.stdout:
                    self.send_error(500, "ffmpeg snapshot decode failed")
                    return
                jpg = res.stdout
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path.startswith("/h264/"):
                cam = path[len("/h264/"):]
                if cam not in TOPICS:
                    self.send_error(404, "unknown camera")
                    return
                sps, pps, gop, q = _wait_initial_gop(store, nv12_feeder, cam)
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", "video/h264")
                self.end_headers()
                try:
                    if gop:
                        if not _packet_has_sps_pps(gop[0]) and sps is not None and pps is not None:
                            self.wfile.write(sps + pps)
                        for pkt in gop:
                            self.wfile.write(pkt)
                        self.wfile.flush()
                    while rclpy.ok():
                        try:
                            pkt = q.get(timeout=0.5)
                        except queue.Empty:
                            continue
                        self.wfile.write(pkt)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    store.unsubscribe(cam, q)
                return

            if path.startswith("/video/") and path.endswith(".mp4"):
                cam = path[len("/video/"):-len(".mp4")]
                if cam not in TOPICS:
                    self.send_error(404, "unknown camera")
                    return
                sps, pps, gop, q = _wait_initial_gop(store, nv12_feeder, cam)
                if not gop:
                    store.unsubscribe(cam, q)
                    self.send_error(503, "no H.264 stream yet")
                    return
                proc = subprocess.Popen(
                    [
                        FFMPEG_BIN,
                        "-loglevel",
                        "error",
                        "-use_wallclock_as_timestamps",
                        "1",
                        "-f",
                        "h264",
                        "-i",
                        "pipe:0",
                        "-c:v",
                        "copy",
                        "-f",
                        "mp4",
                        "-flush_packets",
                        "1",
                        "-movflags",
                        "empty_moov+default_base_moof+frag_every_frame",
                        "pipe:1",
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                )
                stop_ev = threading.Event()

                def feeder() -> None:
                    try:
                        assert proc.stdin is not None
                        if not _packet_has_sps_pps(gop[0]) and sps is not None and pps is not None:
                            proc.stdin.write(sps + pps)
                        for idx, pkt in enumerate(gop):
                            proc.stdin.write(pkt)
                            proc.stdin.flush()
                            if idx + 1 < len(gop):
                                time.sleep(0.002)
                        while not stop_ev.is_set() and rclpy.ok():
                            try:
                                pkt = q.get(timeout=0.25)
                            except queue.Empty:
                                continue
                            proc.stdin.write(pkt)
                            proc.stdin.flush()
                    except (BrokenPipeError, OSError, ValueError):
                        pass
                    finally:
                        try:
                            if proc.stdin:
                                proc.stdin.close()
                        except OSError:
                            pass

                feed_t = threading.Thread(target=feeder, daemon=True)
                feed_t.start()

                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", "video/mp4")
                self.end_headers()
                try:
                    assert proc.stdout is not None
                    while rclpy.ok():
                        chunk = proc.stdout.read(8192)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    stop_ev.set()
                    store.unsubscribe(cam, q)
                    try:
                        proc.terminate()
                        proc.wait(timeout=1.5)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=1.0)
                        except Exception:
                            pass
                    feed_t.join(timeout=1.0)
                return

            self.send_error(404, "not found")

    return Handler


class ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


class Nv12Feeder:
    """Dynamically subscribes to raw rgb8/bgr8 topics only when clients need H.264/snap."""

    def __init__(self, node: Node, store: H264StreamStore, target_fps: float = 12.0) -> None:
        self._node = node
        self._store = store
        self._min_dt = 1.0 / max(target_fps, 1.0)
        self._last_ts: Dict[str, float] = {k: 0.0 for k in RAW_TOPICS}
        self._sub_lock = threading.Lock()
        self._subs: Dict[str, Optional[object]] = {k: None for k in RAW_TOPICS}
        self._pubs = {
            cam: node.create_publisher(ROSImage, topic, 2)
            for cam, topic in NV12_TOPICS.items()
        }
        node.create_timer(0.5, self._reconcile_subs)

    def ensure_subscribed(self, cam: str) -> None:
        with self._sub_lock:
            if self._subs[cam] is None:
                self._subs[cam] = self._node.create_subscription(
                    ROSImage, RAW_TOPICS[cam], lambda msg, c=cam: self._on_raw(c, msg), 1
                )

    def _reconcile_subs(self) -> None:
        for cam in RAW_TOPICS:
            need = self._store.needs_stream(cam)
            with self._sub_lock:
                sub = self._subs[cam]
                if need and sub is None:
                    self._subs[cam] = self._node.create_subscription(
                        ROSImage, RAW_TOPICS[cam], lambda msg, c=cam: self._on_raw(c, msg), 1
                    )
                elif not need and sub is not None:
                    self._subs[cam] = None
                    try:
                        self._node.destroy_subscription(sub)
                    except Exception:
                        pass

    def _on_raw(self, cam: str, msg: ROSImage) -> None:
        if not self._store.needs_stream(cam):
            return
        now = time.monotonic()
        if now - self._last_ts[cam] < self._min_dt:
            return
        h, w = int(msg.height), int(msg.width)
        if h <= 0 or w <= 0 or (h % 2) != 0 or (w % 2) != 0:
            return
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        expected = h * w * 3
        if arr.size < expected:
            return
        img = arr[:expected].reshape((h, w, 3))
        cvt = cv2.COLOR_BGR2YUV_I420 if msg.encoding == "bgr8" else cv2.COLOR_RGB2YUV_I420
        i420 = cv2.cvtColor(img, cvt)
        y = i420[:h, :]
        u_len = (h * w) // 4
        u = i420[h:, :].reshape(-1)[:u_len].reshape((h // 2, w // 2))
        v = i420[h:, :].reshape(-1)[u_len : u_len * 2].reshape((h // 2, w // 2))
        uv = np.empty((h // 2, w), dtype=np.uint8)
        uv[:, 0::2] = u
        uv[:, 1::2] = v

        out = ROSImage()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = ""
        out.height = h
        out.width = w
        out.encoding = "nv12"
        out.is_bigendian = 0
        out.step = w
        out.data = np.vstack([y, uv]).tobytes()
        self._pubs[cam].publish(out)
        self._last_ts[cam] = now


def main() -> None:
    parser = argparse.ArgumentParser(description="ROS 2 Jazzy qrb_ros_video H.264 preview server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    signal.signal(signal.SIGINT, lambda *_: os._exit(0))
    node = Node("cam_preview_ros2_server")
    store = H264StreamStore()
    ctrl = RobotControlBridge(node)
    feeder = Nv12Feeder(node, store, target_fps=12.0)
    for cam, topic in TOPICS.items():
        node.create_subscription(CompressedImage, topic, lambda msg, c=cam: store.update(c, msg), 10)

    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    spin_t = threading.Thread(target=executor.spin, daemon=True)
    spin_t.start()

    server = ReuseThreadingHTTPServer((args.host, args.port), make_handler(store, feeder, ctrl))
    server.daemon_threads = True
    node.get_logger().info(f"qrb_ros_video H.264 preview server listening on http://{args.host}:{args.port}")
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
