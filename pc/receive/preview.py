"""运行时浏览器预览：把每帧合成图以 MJPEG 推给任何浏览器。

为什么不用 cv2.imshow：
  - 通过 SSH 启动的进程在 macOS 上拿不到 WindowServer，窗口不显示；
  - 服务器上往往没有 X11；
  - 浏览器方案不需要装任何东西，手机/另一台机器也能看。

用法（在 pc.receive.live 里）：
    python -m pc.receive.live ... --preview-port 8080
    浏览器打开 http://<PC 的 IP>:8080/   （同一网段即可）
"""
from __future__ import annotations

import json
import math
import queue
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional, Sequence

import cv2
import numpy as np


def _local_ip() -> str:
    """猜一个对局域网可见的地址（不真的发包）。失败就返回 127.0.0.1。"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def validate_depth_range(depth_range_m: Optional[Sequence[float]]) -> Optional[tuple[float, float]]:
    """校验预览的固定米制色标；None 保留逐帧自适应。"""
    if depth_range_m is None:
        return None
    message = "深度色标需要两个有限的米数，满足 0 < MIN < MAX"
    if isinstance(depth_range_m, (str, bytes)):
        raise ValueError(message)
    try:
        lo, hi = depth_range_m
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not (0.0 < lo < hi and math.isfinite(hi)):
        raise ValueError(message)
    return lo, hi


def _limits(d, mask):
    # 布尔索引已生成独占的一维副本；percentile 可原地 partition，不碰米制输入。
    samples = d[mask]
    if not samples.size:
        return None
    lo, hi = np.percentile(samples, (2, 98), overwrite_input=True)
    return lo, hi


def _depth_view(depth, valid, fixed, *, need_bar):
    d = np.asarray(depth, dtype=np.float32)
    positive = np.isfinite(d) & (d > 0)
    mask = positive if valid is None else positive & np.asarray(valid, dtype=bool)
    if fixed is None:
        limits = bar = _limits(d, mask)
        # 旧色图只看 fused.valid，旧状态条看所有正有限 Z，两者未必相同。
        if need_bar and mask is not positive and not np.array_equal(mask, positive):
            bar = _limits(d, positive)
        if limits is None:
            return np.zeros((*d.shape, 3), np.uint8), bar or (0.0, 0.0)
        lo, hi = limits
        if hi - lo < 1e-3:
            hi = lo + 1e-3  # 只扩展颜色分母，状态条仍报告原始分位数
        norm = d - lo  # 保留旧 NumPy 表达式的精度和截断次序
    else:
        lo, hi = bar = fixed
        if not mask.any():
            return np.zeros((*d.shape, 3), np.uint8), bar
        # 命令行可给出任意有限 float 范围，不先把边界压成 float32。
        norm = np.subtract(d, lo, dtype=np.float64)

    span = hi - lo
    # NumPy 1.x 偶尔只在第二步（除法）提升精度；通常可复用减法缓冲。
    out = norm if np.result_type(norm, span) == norm.dtype else None
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        norm = np.divide(norm, span, out=out)
    np.fmax(norm, 0.0, out=norm)  # NaN 也变成 0；下方再将无效色置黑
    np.minimum(norm, 1.0, out=norm)
    norm *= 255
    color = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_TURBO)
    cv2.bitwise_and(color, 0, dst=color, mask=(~mask).view(np.uint8))
    return color, bar


def depth_colormap(depth: np.ndarray, valid: Optional[np.ndarray] = None, *,
                   depth_range_m: Optional[Sequence[float]] = None) -> np.ndarray:
    """Turbo 伪彩色；无效像素为黑。可选固定米制色标仅影响显示。"""
    color, _ = _depth_view(depth, valid, validate_depth_range(depth_range_m), need_bar=False)
    return color


def _as_bgr(img: Any, w: int, h: int) -> np.ndarray:
    if img is None:
        return np.zeros((h, w, 3), np.uint8)
    out = np.asarray(img)
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    if out.shape[1] != w or out.shape[0] != h:
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)
    return out


def _cloud_view(result: Any, calib: Any, w: int, h: int, *,
                stride: int = 4, voxel_size_m: float = 0.03,
                cloud: Optional[tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
    """把点云画成有透视的场景图；没有标定/点时返回黑图。

    之前的 XZ 俯视图只能看平面位置，墙上/桌上的结构看不出来。这里用
    正视 + 轻微俯视的透视投影，不做 yaw，避免地面和整幅点云被拧斜；
    保留 RGB，远处先画、近处后画；水平网格线给深度参照。
    """
    canvas = np.zeros((h, w, 3), np.uint8)
    if cloud is not None:
        pts, colors = cloud
    else:
        if calib is None:
            return canvas
        try:
            from pc.depth.pointcloud import cloud_from_result

            pts, colors = cloud_from_result(
                result, calib,
                stride=max(1, int(stride)),
                max_depth_m=6.0,
                voxel_size_m=float(voxel_size_m),
            )
        except Exception as exc:
            print(f"[preview] 点云视图计算失败: {exc!r}", file=sys.stderr, flush=True)
            return canvas
    pts = np.asarray(pts, np.float32)
    colors = np.asarray(colors, np.uint8)
    if len(pts) == 0:
        return canvas
    # 5 mm 点云可能有几万到十几万点，而预览面板只有几百像素宽；
    # 全量排序/绘制会拖慢主循环。预览抽稀到 3 万点即可，PLY 和 ROS 输出不受影响。
    if len(pts) > 30000:
        step = int(math.ceil(len(pts) / 30000.0))
        pts, colors = pts[::step], colors[::step]
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    ok = (np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
          & (z > 0.2) & (z < 6.0) & (np.abs(x) < 2.8) & (np.abs(y) < 2.0))
    if not ok.any():
        return canvas
    x, y, z, colors = x[ok], y[ok], z[ok], colors[ok]
    # 低光场景的 RGB 很暗，但直接乘 3 再加 50 会把颜色洗成灰白。
    # 用同一个增益乘 BGR，再在 HSV 里补饱和度，亮度上来但色相还在。
    cf = colors.astype(np.float32)
    hi = float(np.percentile(cf, 95)) if cf.size else 0.0
    gain = float(np.clip(220.0 / max(hi, 1.0), 1.0, 6.0))
    cf = np.clip(cf * gain, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    hsv = cv2.cvtColor(cf, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1].astype(np.float32) * 1.5 + 12, 0, 255).astype(np.uint8)
    hsv[..., 2] = np.clip(hsv[..., 2].astype(np.float32) * 1.15, 0, 255).astype(np.uint8)
    colors = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).reshape(-1, 3)

    # 不做 yaw：yaw 会让地面参考线和整幅点云倾斜；轻微俯视保留纵深。
    yaw, pitch = 0.0, np.radians(10.0)
    xp = x * np.cos(yaw) + z * np.sin(yaw)
    zp = -x * np.sin(yaw) + z * np.cos(yaw)
    yp = y * np.cos(pitch) - zp * np.sin(pitch)
    dep = y * np.sin(pitch) + zp * np.cos(pitch)
    ok = dep > 0.2
    xp, yp, zp, dep, colors = xp[ok], yp[ok], zp[ok], dep[ok], colors[ok]
    if len(dep) < 8:
        return canvas
    u = xp / dep
    v = yp / dep
    ulo, uhi = np.percentile(u, [1, 99])
    vlo, vhi = np.percentile(v, [1, 99])
    if uhi - ulo < 1e-6:
        uhi = ulo + 1.0
    if vhi - vlo < 1e-6:
        vhi = vlo + 1.0

    # 关键：u/v 用同一个像素比例，而不是各自铺满宽度/高度。
    # 底部点云格是 3:1 的横条；分别归一化会把点云横向拉扁。
    span_u = max(uhi - ulo, 1e-6)
    span_v = max(vhi - vlo, 1e-6)
    scale = min((w * 0.94) / span_u, (h * 0.88) / span_v)
    cu, cv = (ulo + uhi) * 0.5, (vlo + vhi) * 0.5

    def to_px(uu, vv):
        return (np.asarray(uu) - cu) * scale + w * 0.5, (np.asarray(vv) - cv) * scale + h * 0.5

    def project(px, py, pz):
        qx = px * np.cos(yaw) + pz * np.sin(yaw)
        qz = -px * np.sin(yaw) + pz * np.cos(yaw)
        qy = py * np.cos(pitch) - qz * np.sin(pitch)
        qd = py * np.sin(pitch) + qz * np.cos(pitch)
        return qx / np.maximum(qd, 1e-6), qy / np.maximum(qd, 1e-6)

    # 1 m 间隔的地面参考线（相机坐标 y=1 m，只作视觉参照）。
    for gz in (1.0, 2.0, 3.0, 4.0, 5.0):
        uu, vv = project(np.array([-1.5, 1.5]), np.array([1.0, 1.0]), np.array([gz, gz]))
        xx, yy = to_px(uu, vv)
        p1 = (int(xx[0]), int(yy[0]))
        p2 = (int(xx[1]), int(yy[1]))
        cv2.line(canvas, p1, p2, (45, 45, 45), 1)
        # 小号灰字，只做距离参照；放在线中点并夹在画面内，不压过点云。
        mx = (xx[0] + xx[1]) * 0.5
        my = (yy[0] + yy[1]) * 0.5
        lx = int(min(max(4, mx - 12), w - 26))
        ly = int(min(max(12, my + 4), h - 6))
        cv2.putText(canvas, f"{gz:.0f}m", (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1, cv2.LINE_AA)

    ux, vy = to_px(u, v)
    px = ux.astype(np.int32)
    py = vy.astype(np.int32)
    ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    if not ok.any():
        return canvas
    order = np.argsort(dep[ok])[::-1]
    canvas[py[ok][order], px[ok][order]] = colors[ok][order]
    kernel = np.ones((2, 2), np.uint8) if len(dep) < 30000 else np.ones((1, 1), np.uint8)
    if kernel.shape[0] > 1:
        canvas = cv2.dilate(canvas, kernel)
    cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), (40, 40, 40), 1)
    # 标出实际点云视口：宽底栏里它可能只占中间一条，左右留黑，但点云本身不缩放变形。
    bx0 = max(0, int(w * 0.5 - span_u * scale * 0.5) - 2)
    bx1 = min(w - 1, int(w * 0.5 + span_u * scale * 0.5) + 2)
    by0 = max(0, int(h * 0.5 - span_v * scale * 0.5) - 2)
    by1 = min(h - 1, int(h * 0.5 + span_v * scale * 0.5) + 2)
    cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (55, 55, 55), 1)
    cv2.putText(canvas, f"cloud 3D | {int(ok.sum())} pts | z 0.2-6 m", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    return canvas


def _panel_label(img: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(img, (0, 0), (min(img.shape[1], 250), 24), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (235, 235, 235), 1, cv2.LINE_AA)
    return img


def _status_bar(text: str, width: int) -> np.ndarray:
    bar = np.zeros((28, width, 3), np.uint8)
    cv2.putText(bar, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (230, 230, 230), 1, cv2.LINE_AA)
    return bar


def composite(result: Any, calib: Any, scale: float = 1.0, *,
              depth_range_m: Optional[Sequence[float]] = None,
              include_cloud: bool = False,
              cloud_stride: int = 4,
              cloud_voxel_m: float = 0.03,
              cloud: Optional[tuple[np.ndarray, np.ndarray]] = None,
              raw_left: Any = None,
              raw_right: Any = None,
              show_raw: bool = False) -> np.ndarray:
    """默认左：校正图 + 框，中：深度，右：点云。

    show_raw=True 时改为三行：raw 左/右 + 校正左；校正右 + 深度 +
    有效掩膜；底部整行点云场景。这样能同时看到原始双目、校正结果和
    场景轮廓，点云也不会被挤在 1/3 宽的面板里。
    """
    fixed = validate_depth_range(depth_range_m)
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale 必须为正数")
    left = np.asarray(result.rectified_left)
    if left.ndim == 2:
        left = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    if result.objects:
        from pc.validate.visualize import draw_objects

        left = draw_objects(left, result.objects, calib)
    depth, (lo, hi) = _depth_view(result.depth, getattr(result.fused, "valid", None),
                                  fixed, need_bar=True)
    h, w = left.shape[:2]
    if depth.shape[:2] != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
    # 先缩每一格再拼图。之前是拼完 1920×1468 再整体缩放，
    # 预览线程每帧要多花约 30 ms；先缩可以把这部分省掉。
    if scale and abs(scale - 1.0) > 1e-3:
        w = max(1, int(round(w * scale)))
        h = max(1, int(round(h * scale)))
        left = cv2.resize(left, (w, h), interpolation=cv2.INTER_AREA)
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_AREA)

    cov = float(getattr(result.fused, "coverage", 0.0)) * 100.0
    total = float(result.timings_ms.get("total", 0.0))
    pair_id = result.meta.get("pair_id", result.frame_id) if hasattr(result, "meta") else result.frame_id
    age = result.meta.get("age_ms") if hasattr(result, "meta") else None
    info = f"pair {pair_id} | objects {len(result.objects)} | coverage {cov:.1f}% | {total:.0f} ms"
    if age is not None:
        info += f" | age {float(age):.0f} ms"
    if (getattr(result, "meta", None) or {}).get("low_light"):
        info += " | LOW LIGHT"
    if fixed is None:
        text = f"{info} | Z 2-98%: {lo:.2f}-{hi:.2f} m"
    else:
        text = f"Z fixed: min={lo} m max={hi} m | {info}"

    if show_raw:
        raw_l = _as_bgr(raw_left, w, h)
        raw_r = _as_bgr(raw_right, w, h)
        rect_r = _as_bgr(getattr(result, "rectified_right", None), w, h)
        valid = getattr(result.fused, "valid", None)
        if valid is None:
            mask = np.zeros((h, w, 3), np.uint8)
        else:
            mask = np.where(np.asarray(valid) > 0, 255, 0).astype(np.uint8)
            mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        rows = [
            [_panel_label(raw_l.copy(), "raw left"),
             _panel_label(raw_r.copy(), "raw right"),
             _panel_label(left.copy(), "rect left + objects")],
            [_panel_label(rect_r.copy(), "rect right"),
             _panel_label(depth.copy(), "depth"),
             _panel_label(mask, "valid mask")],
        ]
        total_w = 3 * w
        panels_h = 2 * h
        if include_cloud:
            cloud_panel = _cloud_view(result, calib, total_w, h,
                                      stride=cloud_stride,
                                      voxel_size_m=cloud_voxel_m,
                                      cloud=cloud)
            rows.append([cloud_panel])
            panels_h += h
        panel = np.zeros((panels_h + 28, total_w, 3), dtype=np.result_type(left.dtype, np.uint8))
        for r, row in enumerate(rows):
            if len(row) == 1:
                panel[r * h:(r + 1) * h] = row[0]
            else:
                for c, part in enumerate(row):
                    panel[r * h:(r + 1) * h, c * w:(c + 1) * w] = part
        panel[panels_h:] = _status_bar(text, total_w)
    else:
        panels = [left, depth]
        if include_cloud:
            panels.append(_cloud_view(result, calib, w, h,
                                      stride=cloud_stride,
                                      voxel_size_m=cloud_voxel_m,
                                      cloud=cloud))
        total_w = w * len(panels)
        panel = np.zeros((h + 28, total_w, 3), dtype=np.result_type(left.dtype, np.uint8))
        for i, part in enumerate(panels):
            panel[:h, i * w:(i + 1) * w] = part
        panel[h:] = _status_bar(text, total_w)
    return panel


def _page(title: str) -> bytes:
    # 页面只保留处理结果和读数；用最小布局让整幅图适配浏览器窗口，不出现滚动条。
    html = """<!doctype html>
<html><head><meta charset="utf-8">
<style>
html,body{margin:0;height:100%;background:#000;color:#ddd;font:12px monospace;overflow:hidden}
body{display:flex;flex-direction:column}
#s{padding:2px 6px;white-space:nowrap;overflow:hidden}
#links{position:fixed;right:4px;top:2px;background:#000;padding:1px 4px}
#links a{color:#9cf;text-decoration:none;margin-left:6px}
#stage{flex:1;min-height:0;display:flex;align-items:center;justify-content:center}
#stage img{width:100%;height:100%;object-fit:contain;display:block}
</style></head>
<body>
<div id="s">等待第一帧...</div>
<div id="links"><a href="/snapshot.jpg">快照</a><a href="/stats.json">统计</a></div>
<div id="stage"><img src="/stream" alt="实时画面"></div>
<script>
setInterval(async () => {
  try {
    const r = await fetch('/stats.json'); const j = await r.json();
    let text = '帧 ' + j.pair_id + ' | ' + j.fps.toFixed(1) + ' fps | ' +
      '覆盖率 ' + j.coverage_pct.toFixed(1) + '% | ' + j.total_ms.toFixed(0) + ' ms';
    if (j.objects !== undefined) text += ' | 目标 ' + j.objects;
    if (j.age_ms !== null && j.age_ms !== undefined) text += ' | 延迟 ' + j.age_ms.toFixed(0) + ' ms';
    if (j.low_light) text += ' | 照度低';
    if (j.preview_ms !== undefined) text += ' | 预览 ' + j.preview_ms.toFixed(0) + ' ms';
    document.getElementById('s').textContent = text;
  } catch (e) {}
}, 1000);
</script>
</body></html>"""
    return html.encode("utf-8")


class PreviewServer:
    """单帧槽 + MJPEG 广播。线程安全；没有客户端时开销只有一次 JPEG 编码。"""

    def __init__(self, host: str = "0.0.0.0", port: int = 8080,
                 quality: int = 80, title: str = "双目 3D 实时预览") -> None:
        self.host = host
        self.quality = int(quality)
        self.title = title
        self._cond = threading.Condition()
        self._streams: set[socket.socket] = set()
        self._jpeg: Optional[bytes] = None
        self._seq = 0
        self._stats: Dict[str, Any] = {"pair_id": -1, "fps": 0.0,
                                       "coverage_pct": 0.0, "total_ms": 0.0}
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._port = int(port)

    # ------------------------------------------------------------------ #
    @property
    def port(self) -> int:
        httpd = self._httpd
        return int(httpd.server_address[1]) if httpd is not None else self._port

    @property
    def url(self) -> str:
        httpd = self._httpd
        host = httpd.server_address[0] if httpd is not None else self.host
        if host in ("", "0.0.0.0"):
            host = _local_ip()
        return "http://{}:{}/".format(host, self.port)

    def start(self) -> "PreviewServer":
        srv = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, fmt, *args):  # 静音，别刷终端
                return

            def do_GET(self):  # noqa: N802 (http.server 接口)
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    body = _page(srv.title)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/snapshot.jpg":
                    with srv._cond:
                        buf = srv._jpeg
                    if buf is None:
                        self.send_error(503, "no frame yet")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(buf)))
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self.wfile.write(buf)
                elif path == "/stats.json":
                    with srv._cond:
                        body = json.dumps(srv._stats, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/stream":
                    self._stream()
                else:
                    self.send_error(404)

            def _stream(self):
                with srv._cond:
                    if srv._httpd is not self.server:
                        return
                    srv._streams.add(self.connection)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    last = -1
                    while True:
                        with srv._cond:
                            srv._cond.wait_for(lambda: srv._httpd is not self.server or
                                               (srv._jpeg is not None and srv._seq != last))
                            if srv._httpd is not self.server:
                                return
                            last, buf = srv._seq, srv._jpeg
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(
                            "Content-Length: {}\r\n\r\n".format(len(buf)).encode("ascii"))
                        self.wfile.write(buf)
                        self.wfile.write(b"\r\n")
                except OSError:  # 客户端断连或 close() 打断阻塞的 write
                    return
                finally:
                    with srv._cond:
                        srv._streams.discard(self.connection)

        self._httpd = ThreadingHTTPServer((self.host, self._port), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, name="preview-http", daemon=True)
        self._thread.start()
        return self

    # ------------------------------------------------------------------ #
    def update(self, frame_bgr: np.ndarray, stats: Optional[Dict[str, Any]] = None) -> None:
        ok, buf = cv2.imencode(".jpg", frame_bgr,
                               [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
        if not ok:
            return
        data = buf.tobytes()
        with self._cond:
            self._jpeg = data
            self._seq += 1
            if stats:
                self._stats.update(stats)
            self._cond.notify_all()

    def close(self, timeout_s: float = 2.0) -> None:
        with self._cond:
            httpd, self._httpd = self._httpd, None
            thread = self._thread
            if httpd is None and thread is None:
                return
            streams = tuple(self._streams)
            self._cond.notify_all()  # 包括从未收到首帧、或正等下一帧的 /stream
        for conn in streams:
            try:
                conn.shutdown(socket.SHUT_RDWR)  # 慢客户端可能正堵在 sendall，而非 wait_for
            except OSError:
                pass  # 已断开
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)
        if thread is not None and thread.is_alive():
            print(f"[preview] HTTP 线程未在 {timeout_s:.1f}s 内退出", file=sys.stderr, flush=True)
            self._thread = thread
        else:
            self._thread = None


class PreviewWorker:
    """把七格合成/编码放到独立线程，主循环只提交最新一帧。

    预览是纯显示，慢一帧不能拖住 pipeline 的接收和结果消费。队列深度 1，
    新帧进来时丢掉未开始渲染的旧帧；页面始终取最新，不补播。
    """

    def __init__(self, server: PreviewServer, queue_depth: int = 1,
                 observer: Optional[Callable[[str, Dict[str, Any]], None]] = None) -> None:
        self._server = server
        # Opt-in diagnostic observer called as observer(kind, fields) from the
        # preview-worker thread; failures never affect preview/pipeline behavior.
        self._observer = observer
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(queue_depth)))
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        self._dropped = 0
        self._error: Optional[BaseException] = None

    @property
    def dropped(self) -> int:
        return self._dropped

    def _observe(self, kind: str, **fields: Any) -> None:
        observer = self._observer
        if observer is None:
            return
        try:
            observer(kind, fields)
        except Exception as exc:  # diagnostics must never break preview
            print(f"[preview] timing observer failed: {exc!r}", file=sys.stderr, flush=True)

    @property
    def error(self) -> Optional[BaseException]:
        return self._error

    def start(self) -> "PreviewWorker":
        if self._thread is None and not self._closed:
            self._thread = threading.Thread(target=self._run, name="preview-worker", daemon=True)
            self._thread.start()
        return self

    def submit(self, *, result: Any, calib: Any, scale: float = 1.0,
               depth_range_m: Optional[Sequence[float]] = None,
               include_cloud: bool = False, cloud_stride: int = 4,
               cloud_voxel_m: float = 0.03, cloud: Any = None,
               raw_left: Any = None, raw_right: Any = None,
               show_raw: bool = False, stats: Optional[Dict[str, Any]] = None) -> None:
        if self._closed:
            return
        job = (result, calib, float(scale), depth_range_m, bool(include_cloud),
               int(cloud_stride), float(cloud_voxel_m), cloud,
               raw_left, raw_right, bool(show_raw), dict(stats or {}))
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._dropped += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(job)
            except queue.Full:
                self._dropped += 1

    def close(self, timeout_s: float = 2.0) -> bool:
        """停止预览线程：丢弃未开始的旧帧（计入 dropped）、放 sentinel、join。

        幂等；join 超时的线程引用会保留，再次调用 close() 会继续等待。
        """
        self._closed = True
        while True:
            try:
                self._queue.get_nowait()
                self._dropped += 1
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)
        if thread is not None and not thread.is_alive():
            self._thread = None
        alive = thread is not None and thread.is_alive()
        if alive:
            print(f"[preview] 预览线程未在 {timeout_s:.1f}s 内退出", file=sys.stderr, flush=True)
        return not alive

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            (result, calib, scale, depth_range_m, include_cloud, cloud_stride,
             cloud_voxel_m, cloud, raw_left, raw_right, show_raw, stats) = job
            try:
                t0_ns = time.perf_counter_ns()
                t0 = time.perf_counter()
                view = composite(
                    result, calib, scale,
                    depth_range_m=depth_range_m,
                    include_cloud=include_cloud,
                    cloud_stride=cloud_stride,
                    cloud_voxel_m=cloud_voxel_m,
                    cloud=cloud,
                    raw_left=raw_left, raw_right=raw_right,
                    show_raw=show_raw,
                )
                stats["preview_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                self._server.update(view, stats)
                self._observe(
                    "preview",
                    pair_id=stats.get("pair_id"),
                    compose_ms=stats["preview_ms"],
                    total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    t_start_ns=t0_ns,
                    t_end_ns=time.perf_counter_ns(),
                )
            except BaseException as exc:  # 预览坏了不能把整条 live 停掉，但记录错误继续下一帧
                self._error = exc
                print(f"[preview] 合成失败: {exc!r}", file=sys.stderr, flush=True)