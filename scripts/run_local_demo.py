"""
银龄慧眼（SilverEye-Base）本地实时 AI 视频/图片/音频/截屏鉴伪 Web 服务。
直接加载本机 checkpoints/onnx_export/ 下的 4 个 ONNX 子图，零云端上传、秒级出结果。
启动方式：
  D:\\SilverEye-Workspace\\.venv\\Scripts\\python.exe D:\\SilverEye-Workspace\\scripts\\run_local_demo.py
浏览器打开：
  http://127.0.0.1:7860
"""
import argparse
import email.parser
import json
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from silvereye.env_config import setup_d_drive_env
from silvereye.inference import SilverEyeONNXEngine

setup_d_drive_env()

UI_PATH = Path(__file__).resolve().parents[1] / "src" / "silvereye" / "demo_ui.html"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".flv"}


def parse_multipart(content_type: str, body: bytes):
    """纯 Python 标准库解析 multipart/form-data（兼容 Python 3.12+，不依赖已移除的 cgi 模块）。"""
    raw = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = email.parser.BytesParser().parsebytes(raw)
    fields = {}
    file_name = None
    file_bytes = None
    for part in msg.walk():
        if part.get_content_maintype() == "multipart":
            continue
        disp = part.get("Content-Disposition", "")
        name = part.get_param("name", header="Content-Disposition")
        fname = part.get_param("filename", header="Content-Disposition")
        payload = part.get_payload(decode=True) or b""
        if fname is not None:
            file_name = str(fname)
            file_bytes = payload
        elif name is not None:
            fields[str(name)] = payload.decode("utf-8", errors="ignore")
    return fields, file_name, file_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description="银龄慧眼本地实时鉴伪检测台")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    print("[SilverEye Demo] Loading 4 ONNX models into local ONNX Runtime...", flush=True)
    engine = SilverEyeONNXEngine()
    print(f"[SilverEye Demo] Ready! Calibration thresholds: vis={engine.cal['th_m3_v']:.3f}, aud={engine.cal['th_m3_a']:.3f}", flush=True)

    class DemoHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *a):
            return

        def _send_json(self, obj, code=200):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                html = UI_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif self.path == "/api/health":
                self._send_json({"ok": True, "calibration": engine.cal})
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 250 * 1024 * 1024:
                    self._send_json({"error": "请求体积异常（单文件上限 250 MB）"}, 400)
                    return
                body = self.rfile.read(length)

                if self.path == "/api/analyze":
                    ctype = self.headers.get("Content-Type", "")
                    fields, fname, fbytes = parse_multipart(ctype, body)
                    if not fbytes or not fname:
                        self._send_json({"error": "未收到上传文件"}, 400)
                        return
                    text = fields.get("text", "")
                    ext = Path(fname).suffix.lower()
                    if ext in IMAGE_EXTS:
                        res = engine.analyze_image(fbytes, text=text)
                    elif ext in AUDIO_EXTS:
                        with tempfile.TemporaryDirectory() as td:
                            p = Path(td) / f"in{ext}"
                            p.write_bytes(fbytes)
                            res = engine.analyze_audio_file(p, text=text)
                    elif ext in VIDEO_EXTS:
                        with tempfile.TemporaryDirectory() as td:
                            p = Path(td) / f"in{ext}"
                            p.write_bytes(fbytes)
                            res = engine.analyze_video_file(p, text=text)
                    else:
                        # 尝试按图像再按视频兜底
                        try:
                            res = engine.analyze_image(fbytes, text=text)
                        except Exception:
                            with tempfile.TemporaryDirectory() as td:
                                p = Path(td) / "in.mp4"
                                p.write_bytes(fbytes)
                                res = engine.analyze_video_file(p, text=text)
                    self._send_json(res)

                elif self.path == "/api/analyze_text":
                    payload = json.loads(body.decode("utf-8"))
                    txt = str(payload.get("text", ""))
                    t_res = engine._run_text(txt)
                    fusion = engine._fuse_and_advise(None, None, t_res)
                    self._send_json({
                        "media_type": "text_only",
                        "elapsed_ms": 12.0,
                        "summary": fusion,
                        "vision_detail": None,
                        "audio_detail": None,
                        "text_detail": {k: v for k, v in t_res.items() if k != "feat_t"} if t_res else None,
                    })

                elif self.path == "/api/capture_screen":
                    payload = json.loads(body.decode("utf-8"))
                    txt = str(payload.get("text", ""))
                    crop = bool(payload.get("center_crop", True))
                    res = engine.analyze_screen_capture(center_crop=crop, text=txt)
                    self._send_json(res)

                else:
                    self._send_json({"error": "Unknown endpoint"}, 404)
            except Exception as e:
                self._send_json({"error": f"{type(e).__name__}: {e}"}, 500)

    srv = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"[SilverEye Demo] Live UI listening at http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
