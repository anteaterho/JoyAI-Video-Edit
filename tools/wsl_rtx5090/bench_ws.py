"""Throughput benchmark for the JoyAI streaming server.

Usage: python bench_ws.py VIDEO --mode file|camera [--frames N] [--fps 24]
  file   : source="file" (server waits for capacity) -> max sustained throughput
  camera : paced at --fps like a webcam (server drops excess) -> real-time behaviour
"""
import argparse, asyncio, json, time, io, base64
import av
from PIL import Image
import websockets


def load_frames(path, n, w, h):
    frames = []
    while len(frames) < n:
        with av.open(path) as c:
            for f in c.decode(video=0):
                img = f.to_image().convert("RGB").resize((w, h), Image.BICUBIC)
                b = io.BytesIO(); img.save(b, "JPEG", quality=90)
                frames.append(b.getvalue())
                if len(frames) >= n:
                    break
    return frames


async def main(a):
    frames = load_frames(a.video, a.frames, a.width, a.height)
    print(f"loaded {len(frames)} frames {a.width}x{a.height}", flush=True)
    async with websockets.connect(a.url, max_size=None, ping_interval=None) as ws:
        wait_until = time.perf_counter() + 20
        while True:
            m = json.loads(await asyncio.wait_for(ws.recv(), timeout=25))
            if m.get("type") == "session_granted":
                break
            if time.perf_counter() > wait_until:
                raise SystemExit(f"session busy (another client holds the GPU session): {m}")
        start = {"type": "start", "prompt": a.prompt, "profile_timings": True,
                 "detection_mode": "off", "width": a.width, "height": a.height, "fps": a.fps}
        if a.mode == "file":
            start["source"] = "file"
        if a.ref:
            start["ref_image"] = "data:image/png;base64," + base64.b64encode(open(a.ref, "rb").read()).decode()
        await ws.send(json.dumps(start))

        stats = {"out": 0, "first_out": None, "last_out": None, "chunks": 0, "drops": 0, "types": {}}
        sent_done = asyncio.Event()

        async def sender():
            t0 = time.perf_counter()
            for i, fb in enumerate(frames):
                if a.mode == "camera":
                    target = t0 + i / a.fps
                    d = target - time.perf_counter()
                    if d > 0:
                        await asyncio.sleep(d)
                await ws.send(fb)
            stats["send_s"] = time.perf_counter() - t0
            sent_done.set()

        async def receiver():
            idle_deadline = None
            while True:
                try:
                    m = await asyncio.wait_for(ws.recv(), timeout=1.0)
                except asyncio.TimeoutError:
                    if sent_done.is_set():
                        if idle_deadline is None:
                            idle_deadline = time.perf_counter() + 6.0
                        elif time.perf_counter() > idle_deadline:
                            return
                    continue
                idle_deadline = None
                now = time.perf_counter()
                if isinstance(m, (bytes, bytearray)):
                    stats["out"] += 1
                    stats["first_out"] = stats["first_out"] or now
                    stats["last_out"] = now
                    continue
                j = json.loads(m)
                t = j.get("type")
                stats["types"][t] = stats["types"].get(t, 0) + 1
                if t == "chunk_done":
                    stats["chunks"] += 1
                    # ack received frames so flow control sees a healthy client
                    await ws.send(json.dumps({"type": "ack", "recv": stats["out"]}))
                elif t == "flow_drop":
                    stats["drops"] += int(j.get("dropped", 1) or 1)
                elif t in ("error", "session_timeout"):
                    print("server:", j, flush=True)

        t_begin = time.perf_counter()
        await asyncio.gather(sender(), receiver())
        try:
            await ws.send(json.dumps({"type": "stop"}))
        except Exception:
            pass

    out = stats["out"]
    span = (stats["last_out"] - stats["first_out"]) if out > 1 else 0
    print(json.dumps({
        "mode": a.mode, "ref": bool(a.ref), "frames_sent": len(frames), "frames_out": out,
        "send_s": round(stats.get("send_s", 0), 2),
        "first_output_latency_s": round(stats["first_out"] - t_begin, 2) if stats["first_out"] else None,
        "output_fps_steady": round((out - 1) / span, 2) if span else None,
        "chunks": stats["chunks"], "msg_types": stats["types"],
    }, indent=1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--mode", choices=["file", "camera"], default="file")
    p.add_argument("--frames", type=int, default=400)
    p.add_argument("--fps", type=float, default=24)
    p.add_argument("--width", type=int, default=840)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--ref", default=None, help="reference image path (RV2V)")
    p.add_argument("--url", default="ws://localhost:8080/ws")
    p.add_argument("--prompt", default="Turn the whole video into a watercolor painting style.")
    asyncio.run(main(p.parse_args()))
