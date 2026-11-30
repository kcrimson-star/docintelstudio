"""
Record a silky-smooth 60fps GitHub overview video (docs/demo.mp4) of the live DocIntel Studio app.

Combines:
- 60fps spring-eased Intro & Outro motion cards
- Live Chromium CDP screencast recording of the running FastAPI + DocIntel Studio server
- Injected Bezier-eased virtual cursor, tactile click ripples, and minimal chapter pill
- Hardware-compatible H.264 60fps MP4 encoding via imageio-ffmpeg
"""

from __future__ import annotations

import asyncio
import base64
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
import uvicorn
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from playwright.async_api import async_playwright
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WIDTH = 1440
HEIGHT = 900
FPS = 60


def _ease_out_expo(t: float) -> float:
    return 1.0 if t >= 1.0 else 1.0 - math.pow(2.0, -10.0 * max(0.0, t))


def _ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4 * t * t * t if t < 0.5 else 1 - pow(-2 * t + 2, 3) / 2


def _make_pdf(path: Path, lines: List[str]) -> None:
    c = canvas.Canvas(str(path), pagesize=letter)
    y = 750
    c.setFont("Helvetica", 11)
    for line in lines:
        c.drawString(50, y, line)
        y -= 20
    c.save()


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _render_motion_card_frames(
    out_dir: Path,
    prefix: str,
    title: str,
    subtitle: str,
    pills: List[str],
    duration_sec: float = 2.6,
    fade_out_end: bool = False,
) -> List[Path]:
    """Render 60fps keynote-style motion-blur title/outro frames using Pillow + OpenCV."""
    total_frames = int(duration_sec * FPS)
    font_title = _load_font(62, bold=True)
    font_sub = _load_font(24, bold=False)
    font_pill = _load_font(18, bold=False)
    font_badge = _load_font(20, bold=True)

    # Pre-render static high-res backdrop with subtle radial ambient glow
    base = Image.new("RGB", (WIDTH, HEIGHT), (11, 12, 16))
    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((180, -180, 1260, 560), fill=(59, 130, 246, 36))
    gd.ellipse((780, 320, 1520, 980), fill=(16, 185, 129, 24))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=90))
    base = Image.alpha_composite(base.convert("RGBA"), glow).convert("RGB")

    frames_out: List[Path] = []
    for f in range(total_frames):
        t = f / max(total_frames - 1, 1)
        enter = _ease_out_expo(min(1.0, t / 0.38))
        exit_alpha = 1.0
        if fade_out_end and t > 0.78:
            exit_alpha = 1.0 - _ease_in_out_cubic((t - 0.78) / 0.22)

        # Render foreground text layer at full crispness then composite with scale + motion blur
        fg = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        d = ImageDraw.Draw(fg)

        # Brand badge "DI"
        bx, by = WIDTH // 2 - 28, HEIGHT // 2 - 155
        d.rounded_rectangle((bx, by, bx + 56, by + 56), radius=16, fill=(59, 130, 246, 255))
        d.text((bx + 28, by + 28), "DI", font=font_badge, fill=(255, 255, 255, 255), anchor="mm")

        # Title + Subtitle
        d.text((WIDTH // 2, HEIGHT // 2 - 42), title, font=font_title, fill=(243, 245, 248, 255), anchor="mm")
        d.text((WIDTH // 2, HEIGHT // 2 + 24), subtitle, font=font_sub, fill=(152, 162, 179, 255), anchor="mm")

        # Pills row
        pill_widths = []
        for p in pills:
            bbox = d.textbbox((0, 0), p, font=font_pill)
            pill_widths.append((bbox[2] - bbox[0]) + 32)
        total_w = sum(pill_widths) + 14 * max(len(pills) - 1, 0)
        cur_x = (WIDTH - total_w) // 2
        py = HEIGHT // 2 + 86
        for p, pw in zip(pills, pill_widths):
            d.rounded_rectangle(
                (cur_x, py, cur_x + pw, py + 38),
                radius=19,
                fill=(24, 27, 35, 220),
                outline=(255, 255, 255, 34),
                width=1,
            )
            d.text((cur_x + pw // 2, py + 19), p, font=font_pill, fill=(216, 222, 233, 255), anchor="mm")
            cur_x += pw + 14

        # Apply spring scale + directional Y offset + motion blur on entry
        scale = 0.94 + 0.06 * enter
        y_shift = int((1.0 - enter) * 28)
        blur_px = max(0.0, (1.0 - enter) * 9.0)
        if blur_px > 0.35:
            fg = fg.filter(ImageFilter.GaussianBlur(radius=blur_px))

        new_w, new_h = int(WIDTH * scale), int(HEIGHT * scale)
        fg_scaled = fg.resize((new_w, new_h), Image.Resampling.BICUBIC)
        alpha = fg_scaled.split()[3].point(lambda a: int(a * enter * exit_alpha))
        fg_scaled.putalpha(alpha)

        canvas_img = base.copy().convert("RGBA")
        canvas_img.alpha_composite(fg_scaled, dest=((WIDTH - new_w) // 2, (HEIGHT - new_h) // 2 + y_shift))

        # Subtle sweeping light sheen
        sheen_x = int(-300 + (WIDTH + 600) * t)
        sheen = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sheen)
        sd.polygon([(sheen_x, 0), (sheen_x + 180, 0), (sheen_x - 140, HEIGHT), (sheen_x - 320, HEIGHT)], fill=(255, 255, 255, 9))
        canvas_img = Image.alpha_composite(canvas_img, sheen)

        fpath = out_dir / f"{prefix}_{f:04d}.jpg"
        canvas_img.convert("RGB").save(fpath, quality=94)
        frames_out.append(fpath)

    return frames_out


CURSOR_INJECT_JS = r"""
(() => {
  if (window.__demoCursorReady) return;
  window.__demoCursorReady = true;

  const style = document.createElement('style');
  style.textContent = `
    #demo-cursor {
      position: fixed;
      top: 0; left: 0;
      width: 22px; height: 22px;
      pointer-events: none;
      z-index: 999999;
      transform: translate3d(-100px, -100px, 0);
      filter: drop-shadow(0 4px 10px rgba(0,0,0,0.45));
      will-change: transform;
    }
    .demo-ripple {
      position: fixed;
      width: 14px; height: 14px;
      margin-left: -7px; margin-top: -7px;
      border-radius: 999px;
      border: 2px solid rgba(59, 130, 246, 0.9);
      background: rgba(59, 130, 246, 0.22);
      pointer-events: none;
      z-index: 999998;
      animation: demoRippleAnim 480ms cubic-bezier(0.22, 1, 0.36, 1) forwards;
    }
    @keyframes demoRippleAnim {
      0% { transform: scale(0.6); opacity: 1; }
      100% { transform: scale(3.2); opacity: 0; }
    }
    #demo-chapter {
      position: fixed;
      bottom: 20px;
      left: 24px;
      z-index: 999990;
      display: inline-flex;
      align-items: center;
      gap: 10px;
      padding: 9px 15px;
      border-radius: 999px;
      background: rgba(16, 18, 24, 0.84);
      backdrop-filter: blur(18px) saturate(160%);
      -webkit-backdrop-filter: blur(18px) saturate(160%);
      border: 1px solid rgba(255, 255, 255, 0.14);
      color: #f3f5f8;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 12.5px;
      font-weight: 550;
      box-shadow: 0 12px 32px rgba(0,0,0,0.45);
      transition: opacity 280ms ease, transform 360ms cubic-bezier(0.22, 1, 0.36, 1);
    }
    #demo-chapter .chap-dot {
      width: 7px; height: 7px; border-radius: 999px; background: #3b82f6;
      box-shadow: 0 0 10px #3b82f6;
    }
  `;
  document.head.appendChild(style);

  const cur = document.createElement('div');
  cur.id = 'demo-cursor';
  cur.innerHTML = `<svg viewBox="0 0 24 24" width="22" height="22">
    <path d="M4 2.5 L4 19.5 L8.6 15.1 L12.1 22 L14.7 20.7 L11.2 13.8 L17.6 13.8 Z"
          fill="#ffffff" stroke="#0b0c10" stroke-width="1.6" stroke-linejoin="round"/>
  </svg>`;
  document.body.appendChild(cur);

  const chap = document.createElement('div');
  chap.id = 'demo-chapter';
  chap.innerHTML = `<span class="chap-dot"></span><span id="demo-chapter-text">DocIntel Studio · Live Walkthrough</span>`;
  document.body.appendChild(chap);

  window.__cx = 720;
  window.__cy = 450;

  window.__setChapter = (label) => {
    const el = document.getElementById('demo-chapter-text');
    if (el) el.textContent = label;
  };

  window.__moveCursor = (tx, ty, durationMs = 520) => new Promise(resolve => {
    const sx = window.__cx, sy = window.__cy;
    const start = performance.now();
    // Slight natural Bezier arc
    const mx = (sx + tx) / 2 + (ty - sy) * 0.08;
    const my = (sy + ty) / 2 - (tx - sx) * 0.05;
    function step(now) {
      const p = Math.min(1, (now - start) / durationMs);
      const e = p === 1 ? 1 : 1 - Math.pow(2, -10 * p);
      const inv = 1 - e;
      const x = inv * inv * sx + 2 * inv * e * mx + e * e * tx;
      const y = inv * inv * sy + 2 * inv * e * my + e * e * ty;
      window.__cx = x;
      window.__cy = y;
      cur.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0)`;
      document.dispatchEvent(new PointerEvent('pointermove', { clientX: x, clientY: y, bubbles: true }));
      if (p < 1) requestAnimationFrame(step);
      else resolve();
    }
    requestAnimationFrame(step);
  });

  window.__pulseClick = () => {
    cur.style.transform = `translate3d(${window.__cx.toFixed(1)}px, ${window.__cy.toFixed(1)}px, 0) scale(0.84)`;
    setTimeout(() => {
      cur.style.transform = `translate3d(${window.__cx.toFixed(1)}px, ${window.__cy.toFixed(1)}px, 0) scale(1)`;
    }, 130);
    const rip = document.createElement('div');
    rip.className = 'demo-ripple';
    rip.style.left = window.__cx + 'px';
    rip.style.top = window.__cy + 'px';
    document.body.appendChild(rip);
    setTimeout(() => rip.remove(), 520);
  };
})();
"""


async def _glide_and_click(page, selector: str, move_ms: int = 520, pause_after: float = 0.45) -> None:
    loc = page.locator(selector).first
    await loc.scroll_into_view_if_needed()
    box = await loc.bounding_box()
    if box:
        tx = box["x"] + box["width"] / 2
        ty = box["y"] + box["height"] / 2
        await page.evaluate(f"window.__moveCursor({tx}, {ty}, {move_ms})")
        await page.evaluate("window.__pulseClick()")
        await asyncio.sleep(0.12)
    await loc.click()
    await asyncio.sleep(pause_after)


async def _smooth_scroll(page, delta_y: int, duration_ms: int = 600) -> None:
    await page.evaluate(
        f"""() => new Promise(resolve => {{
            const startY = window.scrollY;
            const start = performance.now();
            function tick(now) {{
                const p = Math.min(1, (now - start) / {duration_ms});
                const e = 1 - Math.pow(1 - p, 3);
                window.scrollTo(0, startY + {delta_y} * e);
                if (p < 1) requestAnimationFrame(tick);
                else resolve();
            }}
            requestAnimationFrame(tick);
        }})"""
    )


async def _run_browser_walkthrough(
    url: str,
    sample_dir: Path,
    live_frames_dir: Path,
) -> List[Tuple[Path, float]]:
    """Run live walkthrough while capturing CDP screencast frames with exact timestamps."""
    inv_pdf = sample_dir / "acme_cloud_invoice.pdf"
    msa_v1 = sample_dir / "msa_v1.pdf"
    msa_v2 = sample_dir / "msa_v2.pdf"

    _make_pdf(
        inv_pdf,
        [
            "TAX INVOICE",
            "Invoice Number: INV-2026-409",
            "Vendor Name: Acme Cloud Systems Pvt Ltd",
            "Buyer Name: Horizon Retail Group",
            "GSTIN: 27ABCDE1234F1Z5",
            "Invoice Date: 2026-06-01",
            "Due Date: 2026-06-30",
            "Enterprise GPU Cluster qty 2 x 1200.00 = 2400.00",
            "Subtotal: INR 2400.00",
            "Tax Amount: INR 432.00",
            "Total Amount: INR 2832.00",
        ],
    )
    _make_pdf(
        msa_v1,
        [
            "MASTER SERVICES AGREEMENT",
            "Contract Title: Cloud Platform MSA v1",
            "Party A: Acme Cloud Systems",
            "Party B: Horizon Retail Group",
            "Effective Date: 2026-01-01",
            "1. Payment Terms",
            "Client shall pay all undisputed invoices within 30 days.",
            "2. Confidentiality",
            "Confidentiality obligations survive for 2 years after termination.",
        ],
    )
    _make_pdf(
        msa_v2,
        [
            "MASTER SERVICES AGREEMENT",
            "Contract Title: Cloud Platform MSA v2",
            "Party A: Acme Cloud Systems",
            "Party B: Horizon Retail Group",
            "Effective Date: 2026-01-01",
            "1. Payment Terms",
            "Client shall pay all undisputed invoices within 45 days.",
            "3. Liability Cap",
            "Total aggregate liability is capped at 12 months of fees paid.",
        ],
    )

    captured: List[Tuple[Path, float]] = []
    frame_counter = 0

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
        page = await context.new_page()
        cdp = await context.new_cdp_session(page)

        def on_frame(event):
            nonlocal frame_counter
            data_b64 = event.get("data")
            session_id = event.get("sessionId")
            ts = event.get("metadata", {}).get("timestamp") or time.time()
            if data_b64:
                fpath = live_frames_dir / f"live_{frame_counter:05d}.jpg"
                fpath.write_bytes(base64.b64decode(data_b64))
                captured.append((fpath, float(ts)))
                frame_counter += 1
            if session_id is not None:
                asyncio.create_task(cdp.send("Page.screencastFrameAck", {"sessionId": session_id}))

        cdp.on("Page.screencastFrame", on_frame)
        await page.goto(url, wait_until="networkidle")
        await page.evaluate(CURSOR_INJECT_JS)

        await cdp.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": 92, "maxWidth": WIDTH, "maxHeight": HEIGHT, "everyNthFrame": 1},
        )
        await asyncio.sleep(0.5)

        # Chapter 1: Guided Bubble Tutorial
        await page.evaluate("window.__setChapter('01 · Interactive Guided Tutorial')")
        await asyncio.sleep(1.3)
        await _glide_and_click(page, "#tour-next", move_ms=500, pause_after=1.0)
        await _glide_and_click(page, "#tour-next", move_ms=480, pause_after=1.0)
        await _glide_and_click(page, "#tour-skip", move_ms=480, pause_after=0.6)

        # Chapter 2: Upload & Extraction
        await page.evaluate("window.__setChapter('02 · Document Upload (Docling OCR + LangGraph)')")
        await _glide_and_click(page, "button[data-tab='upload']", move_ms=520, pause_after=0.6)
        await page.set_input_files("#file-input", str(inv_pdf))
        await asyncio.sleep(0.5)
        await _glide_and_click(page, "#btn-upload-go", move_ms=520, pause_after=0.3)
        await page.wait_for_selector("#doc-detail", state="visible", timeout=60000)
        await asyncio.sleep(0.9)

        # Chapter 3: HITL Review, Confidence Bars & M4 Approval
        await page.evaluate("window.__setChapter('03 · HITL Review, Confidence Scores & M4 Learning')")
        await _smooth_scroll(page, 220, duration_ms=600)
        await asyncio.sleep(0.8)
        await _smooth_scroll(page, -220, duration_ms=500)
        await _glide_and_click(page, "#btn-erp", move_ms=500, pause_after=0.7)
        await _glide_and_click(page, "#btn-approve", move_ms=500, pause_after=1.1)

        # Chapter 4: Contract Clause Diff
        await page.evaluate("window.__setChapter('04 · Contract Clause Comparison')")
        await _glide_and_click(page, "button[data-tab='diff']", move_ms=520, pause_after=0.6)
        await page.set_input_files("#diff-a", str(msa_v1))
        await page.set_input_files("#diff-b", str(msa_v2))
        await asyncio.sleep(0.4)
        await _glide_and_click(page, "#btn-diff-go", move_ms=520, pause_after=0.5)
        await page.wait_for_function(
            "() => document.getElementById('diff-output').innerText.includes('Changed clauses')",
            timeout=60000,
        )
        await asyncio.sleep(1.4)

        # Chapter 5: Built-in MCP Tool Runner
        await page.evaluate("window.__setChapter('05 · Built-in MCP Playground (No Claude Desktop Needed)')")
        await _glide_and_click(page, "button[data-tab='mcp']", move_ms=520, pause_after=0.6)
        await _glide_and_click(page, "#btn-mcp-sample", move_ms=480, pause_after=0.5)
        await _glide_and_click(page, "#btn-mcp-run", move_ms=480, pause_after=1.4)

        # Chapter 6: Searchable FAQ, Command Palette & Adaptive Theme
        await page.evaluate("window.__setChapter('06 · FAQ, Ctrl+K Command Palette & Adaptive Theme')")
        await _glide_and_click(page, "button[data-tab='faq']", move_ms=520, pause_after=0.6)
        await _glide_and_click(page, "#faq-search", move_ms=420, pause_after=0.2)
        await page.fill("#faq-search", "vision")
        await asyncio.sleep(0.9)
        await page.fill("#faq-search", "")
        await _glide_and_click(page, "#btn-cmdk", move_ms=460, pause_after=0.9)
        await page.keyboard.press("Escape")
        await asyncio.sleep(0.35)
        await _glide_and_click(page, "#btn-theme", move_ms=500, pause_after=0.9)
        await _glide_and_click(page, "#btn-theme", move_ms=420, pause_after=0.8)

        await cdp.send("Page.stopScreencast")
        await browser.close()

    return captured


def _encode_final_60fps_mp4(
    intro_frames: List[Path],
    live_frames: List[Tuple[Path, float]],
    outro_frames: List[Path],
    output_mp4: Path,
    work_dir: Path,
) -> None:
    """Assemble intro, exact-timed 60fps live screencast, and outro with smooth cross-dissolves."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    intro_mp4 = work_dir / "intro.mp4"
    live_mp4 = work_dir / "live.mp4"
    outro_mp4 = work_dir / "outro.mp4"

    # 1. Encode 60fps Intro & Outro from numbered image sequences
    subprocess.run(
        [
            ffmpeg_exe, "-y", "-framerate", str(FPS),
            "-i", str(work_dir / "intro_%04d.jpg"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-r", str(FPS),
            str(intro_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            ffmpeg_exe, "-y", "-framerate", str(FPS),
            "-i", str(work_dir / "outro_%04d.jpg"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-r", str(FPS),
            str(outro_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # 2. Build concat manifest for live screencast preserving exact wall-clock durations -> 60fps
    concat_file = work_dir / "live_concat.txt"
    lines: List[str] = []
    for idx, (fpath, ts) in enumerate(live_frames):
        if idx + 1 < len(live_frames):
            dur = max(1.0 / FPS, min(2.5, live_frames[idx + 1][1] - ts))
        else:
            dur = 0.6
        escaped = str(fpath).replace("\\", "/")
        lines.append(f"file '{escaped}'")
        lines.append(f"duration {dur:.5f}")
    if live_frames:
        last_escaped = str(live_frames[-1][0]).replace("\\", "/")
        lines.append(f"file '{last_escaped}'")
    concat_file.write_text("\n".join(lines), encoding="utf-8")

    subprocess.run(
        [
            ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos,fps={FPS}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-r", str(FPS),
            str(live_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Probe exact durations so xfade offsets align cleanly
    def _duration(mp4: Path) -> float:
        res = subprocess.run(
            [ffmpeg_exe, "-i", str(mp4)],
            capture_output=True,
            text=True,
        )
        import re
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", res.stderr)
        if not m:
            return 2.5
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))

    d_intro = _duration(intro_mp4)
    d_live = _duration(live_mp4)
    xfade_dur = 0.55
    offset1 = max(0.5, d_intro - xfade_dur)
    offset2 = max(offset1 + 1.0, offset1 + d_live - xfade_dur)

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_exe, "-y",
            "-i", str(intro_mp4),
            "-i", str(live_mp4),
            "-i", str(outro_mp4),
            "-filter_complex",
            f"[0:v][1:v]xfade=transition=smoothleft:duration={xfade_dur}:offset={offset1:.3f}[v01];"
            f"[v01][2:v]xfade=transition=fade:duration={xfade_dur}:offset={offset2:.3f}[vout]",
            "-map", "[vout]",
            "-c:v", "libx264", "-preset", "slow", "-crf", "17",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-r", str(FPS),
            str(output_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="docintel_video_"))
    try:
        # Isolate demo database & uploads so real workspace stays clean
        os.environ["DOC_INTEL_DATA_DIR"] = str(tmp_dir / "data")
        os.environ["DOC_INTEL_DB_PATH"] = str(tmp_dir / "data" / "demo.db")
        os.environ["DOC_INTEL_UPLOAD_DIR"] = str(tmp_dir / "data" / "uploads")
        os.environ["DOC_INTEL_ENABLE_DOCLING"] = "false"

        from app.api.main import create_app
        from app.pipeline.graph import DocumentIntelligencePipeline
        from app.rag.vector_store import VectorExampleStore
        from app.storage.database import DocumentRepository

        repo = DocumentRepository(tmp_dir / "data" / "demo.db")
        rag = VectorExampleStore(db_path=repo.db_path)
        pipeline = DocumentIntelligencePipeline(vector_store=rag)
        app = create_app(repo=repo, vector_store=rag, pipeline=pipeline)

        port = 8765
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        import httpx
        for _ in range(50):
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5).status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)

        frames_dir = tmp_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        samples_dir = tmp_dir / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)

        print("Rendering 60fps intro & outro motion cards...")
        intro_frames = _render_motion_card_frames(
            frames_dir,
            "intro",
            "DocIntel Studio",
            "Production Document Intelligence & Extraction Agent",
            ["Docling OCR", "LangGraph Self-Correction", "sqlite-vec RAG", "MCP Server"],
            duration_sec=2.6,
        )
        outro_frames = _render_motion_card_frames(
            frames_dir,
            "outro",
            "Ready in One Command",
            "python run.py  ·  http://localhost:8000",
            ["21/21 Pytest Passing", "94.77% Golden F1", "JSON · CSV · Excel", "MCP Included"],
            duration_sec=2.8,
            fade_out_end=True,
        )

        print("Recording live browser walkthrough...")
        live_frames = asyncio.run(
            _run_browser_walkthrough(f"http://127.0.0.1:{port}", samples_dir, frames_dir)
        )
        server.should_exit = True
        print(f"Captured {len(live_frames)} live browser frames. Encoding 60fps MP4...")

        output_mp4 = ROOT / "docs" / "demo.mp4"
        _encode_final_60fps_mp4(intro_frames, live_frames, outro_frames, output_mp4, frames_dir)
        print(f"Saved GitHub demo video to {output_mp4}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
