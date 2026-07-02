#!/usr/bin/env python3
"""
批次測試 /home/roger/progect/school/tennis/ 下所有影片。
對每支影片：上傳 → 分析 → 印出擊球摘要。
"""
import os
import time
import requests

BASE = "http://localhost:5000/api"
VIDEO_DIR = "/home/roger/progect/school/tennis"
DOMINANT_HAND = "right"

videos = sorted(
    f for f in os.listdir(VIDEO_DIR)
    if f.lower().endswith((".mp4", ".avi", ".mov"))
)

print(f"找到 {len(videos)} 支影片\n{'='*60}")

results_summary = []

for vid in videos:
    path = os.path.join(VIDEO_DIR, vid)
    print(f"\n▶ {vid}")

    # 1. 上傳
    try:
        with open(path, "rb") as f:
            resp = requests.post(
                f"{BASE}/upload",
                files={"video": (vid, f, "video/mp4")},
                data={"person_name": "test", "dominant_hand": DOMINANT_HAND},
                timeout=60,
            )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"  ✗ 上傳失敗: {e}")
        results_summary.append({"file": vid, "status": "upload_failed"})
        continue

    if not data.get("success"):
        print(f"  ✗ 上傳錯誤: {data.get('error')}")
        results_summary.append({"file": vid, "status": "upload_failed"})
        continue

    file_id = data["file_id"]
    vi = data.get("video_info", {})
    print(f"  上傳成功  file_id={file_id}  {vi.get('width')}x{vi.get('height')} {vi.get('fps'):.1f}fps {vi.get('duration',0):.1f}s")

    # 2. 啟動分析
    try:
        resp = requests.post(f"{BASE}/analyze/{file_id}", timeout=30)
        resp.raise_for_status()
    except Exception as e:
        print(f"  ✗ 啟動分析失敗: {e}")
        results_summary.append({"file": vid, "status": "analyze_start_failed"})
        continue

    # 3. 輪詢直到完成
    deadline = time.time() + 300  # 最多等 5 分鐘
    status = "processing"
    while time.time() < deadline:
        time.sleep(3)
        try:
            sr = requests.get(f"{BASE}/analyze-status/{file_id}", timeout=10).json()
            status = sr.get("status", "processing")
        except Exception:
            continue

        if status == "completed":
            r = sr.get("results", {})
            shots   = r.get("shots", {})
            speed   = r.get("speed", {})
            calib   = speed.get("calibration_method", "?")
            fps_vid = vi.get("fps", 0)

            total     = shots.get("total_shots", 0)
            forehand  = shots.get("forehand_count", 0)
            backhand  = shots.get("backhand_count", 0)
            pose_avail= shots.get("pose_available", False)
            max_spd   = speed.get("max_speed_kmh", 0)
            avg_spd   = speed.get("avg_speed_kmh", 0)

            # 偵測方法（是否用了 pose fallback）
            shot_method = "ball+pose" if pose_avail and total > 0 else ("pose_only" if pose_avail else "ball_only")

            print(f"  ✓ 完成")
            print(f"    擊球數: {total}  正手:{forehand}  反手:{backhand}  方法:{shot_method}")
            print(f"    速度: max={max_spd:.1f} avg={avg_spd:.1f} km/h  校正:{calib}")
            print(f"    fps={fps_vid:.1f}  pose={'有' if pose_avail else '無'}")

            results_summary.append({
                "file": vid,
                "status": "ok",
                "shots": total,
                "forehand": forehand,
                "backhand": backhand,
                "method": shot_method,
                "max_spd": max_spd,
                "calib": calib,
                "fps": fps_vid,
            })
            break

        elif status == "failed":
            err = sr.get("error", "unknown")
            print(f"  ✗ 分析失敗: {err}")
            results_summary.append({"file": vid, "status": "failed", "error": err})
            break
    else:
        print(f"  ✗ 逾時（>5分鐘）")
        results_summary.append({"file": vid, "status": "timeout"})

# ── 最終彙整 ──────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"{'影片':<35} {'擊球':>4} {'正':>4} {'反':>4} {'km/h最高':>8} {'校正':<12} {'fps':>5}")
print(f"{'-'*35} {'-'*4} {'-'*4} {'-'*4} {'-'*8} {'-'*12} {'-'*5}")
for r in results_summary:
    if r.get("status") == "ok":
        print(f"{r['file']:<35} {r['shots']:>4} {r['forehand']:>4} {r['backhand']:>4} "
              f"{r['max_spd']:>8.1f} {r['calib']:<12} {r['fps']:>5.1f}")
    else:
        print(f"{r['file']:<35} {'ERROR':>4}  {r.get('status','?')}")
