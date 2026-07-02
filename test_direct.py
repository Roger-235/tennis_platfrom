#!/usr/bin/env python3
"""Direct test: run shot detection on 20260514 videos, check FBFB pattern."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'main/smart-tennis/backend'))

VIDEO_DIR = '/home/roger/project/school/tennis'
DOMINANT_HAND = 'right'
TARGET_VIDEOS = sorted(
    f for f in os.listdir(VIDEO_DIR)
    if f.startswith('20260514') and f.endswith('.mp4')
)

def load_tracker():
    from tennis_tracker import TennisTracker
    model_path = os.path.join(os.path.dirname(__file__), 'main/models/tennis_ball/best.pt')
    return TennisTracker(model_path=model_path)

def run_one(vid_name, tracker, detector):
    path = os.path.join(VIDEO_DIR, vid_name)
    print(f"\n{'='*60}")
    print(f"▶ {vid_name}")
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    print(f"  fps={fps:.1f}")

    tracking = tracker.track_ball(path)
    result = detector.detect_shots(path, tracking, dominant_hand=DOMINANT_HAND)
    shots = result['shots']
    pattern = ''.join('F' if s['type']=='forehand' else 'B' for s in shots)
    ok = pattern == 'FBFB'
    print(f"  shots={len(shots)} pattern={pattern or '(none)'}  camera={result.get('camera_side')}  {'✓' if ok else '✗ expected FBFB'}")
    for i, s in enumerate(shots):
        print(f"    [{i+1}] frame={s['frame']} {s['type']:<10} vel={s['swing_velocity']:.1f} "
              f"ball_confirmed={s.get('ball_confirmed')} ball_dist={s.get('ball_distance')}")
    return ok, pattern

def main():
    print("Loading models...")
    tracker = load_tracker()
    from shot_detector import ShotDetector
    detector = ShotDetector(use_pose=True, pose_model_size='l')

    results = []
    for vid in TARGET_VIDEOS:
        ok, pat = run_one(vid, tracker, detector)
        results.append((vid, ok, pat))

    print(f"\n{'='*60}")
    print("SUMMARY:")
    all_ok = True
    for vid, ok, pat in results:
        status = '✓' if ok else '✗'
        print(f"  {status} {vid}: {pat} (expected FBFB)")
        if not ok:
            all_ok = False
    print(f"\n{'ALL PASS' if all_ok else 'SOME FAIL'}")

if __name__ == '__main__':
    main()
