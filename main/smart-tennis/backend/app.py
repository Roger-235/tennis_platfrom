from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import cv2
import json
import numpy as np
from werkzeug.utils import secure_filename
# 假設這些類別在您的專案中存在，如果實際不存在，請確保它們有適當的 Mock
# ❗ 提醒: 確保您的 tennis_tracker, shot_detector, speed_analyzer 類別存在並可匯入
from tennis_tracker import TennisTracker
from shot_detector import ShotDetector
from speed_analyzer import SpeedAnalyzer

# PoseAug 姿態增強模組 (可選)
try:
    from pose_augmentor import (
        PoseAugmentor, PoseAugmentationGenerator, AugmentationConfig,
        create_sample_pose, validate_pose, KEYPOINT_NAMES, SKELETON_BONES
    )
    POSEAUG_AVAILABLE = True
    print("✅ PoseAug 姿態增強模組已載入")
except ImportError as e:
    print(f"⚠️ PoseAug 模組不可用: {e}")
    POSEAUG_AVAILABLE = False

# 預先定義路徑常數 (供後續模組載入使用)
CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))

# VideoPose3D 2D→3D 提升模組
try:
    from videopose3d_lifter import VideoPose3DLifter
    videopose3d_lifter = VideoPose3DLifter()
    VIDEOPOSE3D_AVAILABLE = True

    # 嘗試載入預訓練權重 (優先 poseaug 版本)
    CHECKPOINT_BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(CURRENT_DIR))), 'checkpoint')
    VIDEOPOSE3D_WEIGHT_PATHS = [
        os.path.join(CHECKPOINT_BASE, 'poseaug', 'videopose', 'gt', 'poseaug', 'ckpt_best_dhp_p1.pth.tar'),
        os.path.join(CHECKPOINT_BASE, 'pretrain_baseline', 'videopose', 'gt', 'pretrain', 'ckpt_best.pth.tar'),
    ]
    vp3d_loaded = False
    for wp in VIDEOPOSE3D_WEIGHT_PATHS:
        if os.path.exists(wp):
            if videopose3d_lifter.load_weights(wp):
                vp3d_loaded = True
                break
    if not vp3d_loaded:
        print(f"   VideoPose3D: 未找到權重檔案，搜尋路徑: {CHECKPOINT_BASE}")
        print(f"   將使用啟發式深度估計作為 fallback")
except Exception as e:
    print(f"⚠️ VideoPose3D 模組不可用: {e}")
    VIDEOPOSE3D_AVAILABLE = False
    videopose3d_lifter = None

# PoseAug GAN 模組 (原始論文的 GAN 增強)
try:
    from poseaug_gan import PoseAugGAN
    poseaug_gan = PoseAugGAN()
    POSEAUG_GAN_AVAILABLE = True
    print("✅ PoseAug GAN 模組已載入")

    # 嘗試載入預訓練權重
    GAN_WEIGHTS_DIR = os.path.join(CURRENT_DIR, 'poseaug_weights')
    if os.path.exists(GAN_WEIGHTS_DIR):
        # 搜尋可用的權重檔案
        for f in os.listdir(GAN_WEIGHTS_DIR):
            if f.endswith(('.bin', '.pth', '.pt')):
                weight_path = os.path.join(GAN_WEIGHTS_DIR, f)
                poseaug_gan.load_weights(weight_path)
                break
    else:
        print(f"   預訓練權重目錄不存在: {GAN_WEIGHTS_DIR}")
        print(f"   使用隨機初始化 Generator (可下載權重到此目錄以提升品質)")
except Exception as e:
    print(f"⚠️ PoseAug GAN 模組不可用: {e}")
    POSEAUG_GAN_AVAILABLE = False
    poseaug_gan = None

# VideoPose3D 2D→3D 提升模組

# YOLO 網球拍偵測模組
try:
    from racket_detector import RacketDetector, compute_racket_3d_from_detection
    _racket_model = os.path.join(os.path.dirname(os.path.dirname(CURRENT_DIR)), 'models', 'yolov8n.pt')
    if not os.path.exists(_racket_model):
        _racket_model = 'yolov8n.pt'
    racket_detector = RacketDetector(model_path=_racket_model)
    RACKET_DETECT_AVAILABLE = True
    print(f"YOLO Racket detector loaded: {_racket_model}")
except Exception as e:
    print(f"Racket detector not available: {e}")
    RACKET_DETECT_AVAILABLE = False
    racket_detector = None
import uuid
import re
import math
import threading
from datetime import datetime
import subprocess
import traceback

# ------------------------------------------------------------------
# 執行緒安全：metadata 檔案鎖
#   所有 load_metadata / save_metadata 呼叫必須在持有此鎖的情況下執行，
#   以防止多個請求同時讀寫 JSON 造成資料損毀。
# ------------------------------------------------------------------
_metadata_lock = threading.Lock()

# ------------------------------------------------------------------
# 背景工作追蹤器
#   以 task_id (file_id / batch_id) 為 key，記錄分析任務的即時狀態。
#   操作此 dict 前必須持有 _task_lock。
# ------------------------------------------------------------------
_task_lock = threading.Lock()
_tasks: dict = {}   # task_id -> {'status': str, 'error': str | None}

# UUID v4 格式驗證正規表達式
_UUID_RE = re.compile(
    r'^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$',
    re.IGNORECASE
)

# =========================================================
# 應用程式初始化
# =========================================================
app = Flask(__name__)
# 允許的前端來源，透過環境變數設定，預設僅允許本機開發用的 localhost:3000
_cors_origins = [
    o.strip()
    for o in os.getenv('CORS_ORIGINS', 'http://localhost:3000').split(',')
    if o.strip()
]
CORS(app, origins=_cors_origins)

# 獲取 app.py 所在的目錄 (.../main/smart-tennis/backend) — 已在前面定義
BASE_DIR_MAIN = os.path.dirname(os.path.dirname(CURRENT_DIR))

# 設定路徑：使用專案根目錄下的 uploads 和 output
UPLOAD_FOLDER = os.path.join(BASE_DIR_MAIN, 'uploads') 
OUTPUT_FOLDER = os.path.join(BASE_DIR_MAIN, 'output') 
METADATA_FILE = os.path.join(BASE_DIR_MAIN, 'video_metadata.json') # 元數據檔案路徑

ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024 # 500MB 限制

# 確保資料夾存在
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# 姿態辨識設定
USE_POSE = os.getenv('USE_POSE', 'true').lower() == 'true'
POSE_MODEL_SIZE = os.getenv('POSE_MODEL_SIZE', 'l')  # 'n', 's', 'm', 'l', 'x'

# 初始化分析器
try:
    print(f"📊 姿態辨識設定: USE_POSE={USE_POSE}, POSE_MODEL_SIZE={POSE_MODEL_SIZE}")
    tennis_tracker = TennisTracker(
        use_pose=USE_POSE,
        pose_model_size=POSE_MODEL_SIZE
    )
    shot_detector = ShotDetector(
        use_pose=USE_POSE,
        pose_model_size=POSE_MODEL_SIZE
    )
    speed_analyzer = SpeedAnalyzer()
except Exception as e:
    print(f"警告: 分析器初始化失敗 - {e}。部分路由可能無法使用。")

# =========================================================
# 輔助函數
# =========================================================

def ensure_h264_mp4_safe(input_path: str):
    """嘗試轉碼影片為瀏覽器兼容的 H.264/MP4 格式。"""
    if not input_path.lower().endswith('.mp4'):
        return None
        
    try:
        import imageio_ffmpeg as ioff
        ffmpeg_exe = ioff.get_ffmpeg_exe()
    except Exception:
        print("提示: 建議安裝 imageio-ffmpeg 確保瀏覽器播放，目前跳過轉碼。")
        return None

    tmp_output = input_path.rsplit('.mp4', 1)[0] + '_h264_tmp.mp4'
    
    cmd = [
        ffmpeg_exe,
        '-y',
        '-i', input_path,
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        '-preset', 'veryfast',
        tmp_output
    ]
    
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300) 
        os.replace(tmp_output, input_path)
        print(f"影片轉碼成功: {input_path}")
    except subprocess.CalledProcessError as e:
        print(f"轉碼失敗 (FFmpeg 錯誤碼): {e.returncode}")
        print(e.stderr.decode())
    except Exception as e:
        print(f"轉碼流程發生異常: {e}")
    finally:
        if os.path.exists(tmp_output):
            os.remove(tmp_output)
    
    return input_path

# ---------------------------------------------------------
# 元數據管理輔助函數
# ---------------------------------------------------------

def _load_metadata_unsafe() -> dict:
    """
    從檔案讀取 metadata（無鎖版，呼叫方必須自行持有 _metadata_lock）。
    """
    if not os.path.exists(METADATA_FILE):
        return {}
    try:
        with open(METADATA_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}


def _save_metadata_unsafe(metadata: dict) -> bool:
    """
    將 metadata 寫入檔案（無鎖版，呼叫方必須自行持有 _metadata_lock）。
    """
    try:
        with open(METADATA_FILE, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=4)
        return True
    except Exception as e:
        print(f"儲存元數據失敗: {e}")
        return False


def load_metadata() -> dict:
    """執行緒安全地讀取完整 metadata（回傳副本）。"""
    with _metadata_lock:
        return _load_metadata_unsafe()


def save_metadata(metadata: dict) -> bool:
    """執行緒安全地覆寫完整 metadata。"""
    with _metadata_lock:
        return _save_metadata_unsafe(metadata)


def update_metadata(record_id: str, updates: dict) -> bool:
    """
    執行緒安全地原子更新單一記錄欄位。
    在同一把鎖內完成讀取 → 修改 → 寫入，杜絕 TOCTOU race condition。
    """
    with _metadata_lock:
        metadata = _load_metadata_unsafe()
        if record_id not in metadata:
            metadata[record_id] = {}
        metadata[record_id].update(updates)
        return _save_metadata_unsafe(metadata)
# ---------------------------------------------------------

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _is_valid_uuid(value: str) -> bool:
    """驗證字串是否為合法 UUID v4 格式，防止路徑穿越攻擊。"""
    return bool(_UUID_RE.match(value))


def _get_task(task_id: str) -> dict:
    """執行緒安全地讀取工作狀態，回傳副本。"""
    with _task_lock:
        return dict(_tasks.get(task_id, {'status': 'unknown', 'error': None}))


def _set_task(task_id: str, status: str, error: str = None) -> None:
    """執行緒安全地設定工作狀態。"""
    with _task_lock:
        _tasks[task_id] = {'status': status, 'error': error}

# =========================================================
# API 路由
# =========================================================

@app.route('/api/upload', methods=['POST'])
def upload_video():
    """上傳影片端點 (同步執行)"""
    try:
        if 'video' not in request.files:
            return jsonify({'success': False, 'error': '沒有選擇文件'}), 400
        
        file = request.files['video']
        if file.filename == '':
            return jsonify({'success': False, 'error': '沒有選擇文件'}), 400
        
        person_name = request.form.get('person_name', '未命名球員')
        
        if file and allowed_file(file.filename):
            file_id = str(uuid.uuid4())
            filename = secure_filename(file.filename)
            file_extension = filename.rsplit('.', 1)[1].lower()
            new_filename = f"{file_id}.{file_extension}" 
            
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], new_filename)
            file.save(file_path)

            # 原子寫入 metadata，防止多個同時上傳互相覆蓋
            with _metadata_lock:
                metadata = _load_metadata_unsafe()
                metadata[file_id] = {
                    'person_name': person_name,
                    'original_filename': filename,
                    'upload_time': datetime.now().isoformat(),
                    'status': 'uploaded',
                }
                _save_metadata_unsafe(metadata)
            
            # 獲取影片資訊 (確保 cv2.VideoCapture 可用)
            cap = cv2.VideoCapture(file_path)
            fps = cap.get(cv2.CAP_PROP_FPS); frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            
            return jsonify({
                'success': True,
                'file_id': file_id,
                'filename': filename,
                'person_name': person_name, 
                'ext': file_extension,
                'video_info': {'duration': duration, 'fps': fps, 'width': width, 'height': height, 'frame_count': frame_count}
            })
            
        return jsonify({'success': False, 'error': '不支援的檔案格式'}), 400
        
    except Exception as e:
        print(f"上傳錯誤: {str(e)}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'上傳失敗: {str(e)}'}), 500

def _build_analysis_results(file_id: str, tracking_results: dict,
                             shot_results: dict, speed_results: dict) -> dict:
    """將各模組結果整合為統一的 analysis_results dict（純函數，不含 I/O）。"""
    pose_analysis = shot_results.get('pose_analysis', {})
    pose_available = shot_results.get('pose_available', False)
    shots_with_pose = [s for s in shot_results.get('shots', []) if s.get('pose_score')]
    avg_pose_score = (
        round(sum(s['pose_score'] for s in shots_with_pose) / len(shots_with_pose), 1)
        if shots_with_pose else 0.0
    )
    return {
        'file_id': file_id,
        'timestamp': datetime.now().isoformat(),
        'tracking': tracking_results,
        'shots': shot_results,
        'speed': speed_results,
        'summary': {
            'total_shots': len(shot_results.get('shots', [])),
            'forehand_count': len([s for s in shot_results.get('shots', []) if s.get('type') == 'forehand']),
            'backhand_count': len([s for s in shot_results.get('shots', []) if s.get('type') == 'backhand']),
            'max_speed': speed_results.get('max_speed_kmh', 0.0),
            'avg_speed': speed_results.get('avg_speed_kmh', 0.0),
            'stabilityScore': tracking_results.get('stability_score', 0.0),
            'hitHeight': shot_results.get('average_hit_height', 0.0),
            'hitAngle': shot_results.get('average_hit_angle', 0.0),
            'initial_speed': speed_results.get('avg_initial_speed_kmh', 0.0),
            'speed_calibration_required': speed_results.get('calibration_required', False),
            'pose_available': pose_available,
            'pose_score': avg_pose_score,
            'body_rotation': pose_analysis.get('avg_body_rotation', 0.0),
            'arm_extension': pose_analysis.get('avg_arm_extension', 0.0),
            'knee_bend': pose_analysis.get('avg_knee_bend', 0.0),
            'balance_score': pose_analysis.get('avg_balance_score', 0.0),
            'dominant_side': pose_analysis.get('dominant_side', None),
            'pose_detected_frames': pose_analysis.get('pose_detected_frames', 0),
        },
    }


class OneEuroFilter:
    """
    1€ 濾波器 (Casiez et al. 2012)
    標準解法用於降低姿態估計的時序抖動：低速時強平滑，高速時快速響應。
    MediaPipe 的 pose 平滑器也是用這個。
    """
    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(te, cutoff):
        r = 2.0 * math.pi * cutoff * te
        return r / (r + 1.0)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=np.float32)
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x
        te = max(t - self.t_prev, 1e-6)
        dx = (x - self.x_prev) / te
        a_d = self._alpha(te, self.d_cutoff)
        edx = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(edx)
        a = self._alpha(te, cutoff)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = edx
        self.t_prev = t
        return x_hat


def _smooth_pose_sequence(poses_list):
    """
    對一連串 pose_3d 做 One Euro Filter 平滑。
    poses_list: list of dict，每個含 'pose_3d' (17x3) 和 'timestamp'
    就地修改 pose_3d
    """
    if len(poses_list) < 2:
        return
    # 對每個關節（x,y,z 合併成 51 維向量）獨立一個濾波器
    # 但 OneEuroFilter 可以直接吃 array，所以一個 filter 就夠
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    for ep in poses_list:
        p3d = np.array(ep['pose_3d'], dtype=np.float32)  # (17,3)
        smoothed = filt(p3d.flatten(), ep['timestamp'])
        ep['pose_3d'] = smoothed.reshape(17, 3).tolist()


def _extract_and_save_poses(file_id: str, video_file: str, max_frames: int = None, frame_skip: int = None) -> None:
    """從影片提取 3D 姿態並儲存到 {file_id}_poses.json，供前端直接載入。

    預設會覆蓋整部影片：
    - frame_skip 依 fps 動態決定，目標約 10 個取樣/秒（30fps→skip3, 60fps→skip6, 120fps→skip12）
    - max_frames 設為總幀數/frame_skip，實際上不做額外裁切
    """
    from pose_detector_singleton import get_pose_detector
    detector = get_pose_detector(model_size=POSE_MODEL_SIZE)
    if detector is None:
        return

    cap = cv2.VideoCapture(video_file)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_skip is None:
        frame_skip = max(1, round(fps / 10))    # 約 10 個取樣/秒
    if max_frames is None:
        max_frames = max(1, total_frames // frame_skip + 1)

    extracted_poses = []
    frame_count = 0
    processed_count = 0

    try:
        while cap.isOpened() and processed_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % frame_skip == 0:
                poses = detector.detect_pose(frame)
                if poses and len(poses) > 0:
                    kpts_raw = poses[0].get('keypoints_raw')
                    if kpts_raw is not None:
                        pose_2d = np.array(kpts_raw)[:, :2]
                        confidence = np.array(kpts_raw)[:, 2] if kpts_raw.shape[1] > 2 else np.ones(17)
                        h, w = frame.shape[:2]
                        if VIDEOPOSE3D_AVAILABLE and videopose3d_lifter and videopose3d_lifter.weights_loaded:
                            pose_3d = videopose3d_lifter.lift(pose_2d, frame_width=w, frame_height=h, confidence=confidence)
                            lifting_method = 'VideoPose3D'
                        else:
                            pose_3d = estimate_3d_from_2d(pose_2d, confidence, frame.shape)
                            lifting_method = 'heuristic'

                        hand_info = None
                        if RACKET_DETECT_AVAILABLE and racket_detector:
                            try:
                                racket_data = racket_detector.detect(frame)
                                if racket_data:
                                    rc = np.array(racket_data['center_2d'])
                                    dist_r = np.linalg.norm(rc - pose_2d[10])
                                    dist_l = np.linalg.norm(rc - pose_2d[9])
                                    matched = 'right' if dist_r < dist_l else 'left'
                                    w3d = pose_3d[10] if matched == 'right' else pose_3d[9]
                                    e3d = pose_3d[8] if matched == 'right' else pose_3d[7]
                                    w2d = pose_2d[10] if matched == 'right' else pose_2d[9]
                                    vectors_3d = compute_racket_3d_from_detection(
                                        racket_data, w2d, w3d, e3d, w, h, 0.002
                                    )
                                    hand_info = {
                                        'matched_hand': matched,
                                        'racket_dir_3d': vectors_3d['racket_dir_3d'],
                                        'palm_normal_3d': vectors_3d['palm_normal_3d'],
                                        'racket_bbox': racket_data['bbox'],
                                        'racket_conf': racket_data['confidence'],
                                    }
                            except Exception:
                                pass

                        ball_info = None
                        try:
                            ball_detections = tennis_tracker.detect_tennis_ball(frame)
                            if ball_detections:
                                best_ball = max(ball_detections, key=lambda d: d['confidence'])
                                ball_info = {
                                    'center_2d': list(best_ball['center']),
                                    'bbox': list(best_ball['bbox']),
                                    'confidence': best_ball['confidence'],
                                    'size': list(best_ball['size']),
                                }
                        except Exception:
                            pass

                        extracted_poses.append({
                            'frame_number': frame_count,
                            'timestamp': frame_count / fps,
                            'pose_2d': pose_2d.tolist(),
                            'pose_3d': pose_3d.tolist(),
                            'confidence': confidence.tolist(),
                            'lifting_method': lifting_method,
                            'hand_info': hand_info,
                            'ball_info': ball_info,
                        })
                processed_count += 1
            frame_count += 1
    finally:
        cap.release()

    if not extracted_poses:
        return

    # 全局軌跡計算
    pelvis_2d_list = [(np.array(ep['pose_2d'])[11] + np.array(ep['pose_2d'])[12]) / 2.0
                      for ep in extracted_poses]
    p2d_ref = np.array(extracted_poses[0]['pose_2d'])
    p3d_ref = np.array(extracted_poses[0]['pose_3d'])
    torso_2d = np.linalg.norm((p2d_ref[5] + p2d_ref[6]) / 2 - (p2d_ref[11] + p2d_ref[12]) / 2)
    torso_3d = np.linalg.norm((p3d_ref[5] + p3d_ref[6]) / 2 - (p3d_ref[11] + p3d_ref[12]) / 2)
    scale = torso_3d / torso_2d if torso_2d > 10 else 0.002

    for ep in extracted_poses:
        p3d = np.array(ep['pose_3d'])
        p3d[:, 1] -= p3d[:, 1].min()
        ep['pose_3d'] = p3d.tolist()

    ref = pelvis_2d_list[0]
    for i, ep in enumerate(extracted_poses):
        dx = pelvis_2d_list[i] - ref
        ep['root_position'] = [float(-dx[0] * scale), 0.0, float(-dx[1] * scale)]
        if ep.get('ball_info'):
            bc = np.array(ep['ball_info']['center_2d'])
            p2d = np.array(ep['pose_2d'])
            ankle_y = max(p2d[15][1], p2d[16][1])
            ep['ball_info']['position_3d'] = [
                float(-(bc[0] - ref[0]) * scale),
                float(max(0.0, (ankle_y - bc[1]) * scale)),
                float(-(bc[1] - ref[1]) * scale),
            ]

    # 時序平滑：用 One Euro Filter 降低 VideoPose3D 單幀模型的抖動
    _smooth_pose_sequence(extracted_poses)

    poses_file = os.path.join(app.config['OUTPUT_FOLDER'], f"{file_id}_poses.json")
    methods_used = {p.get('lifting_method', 'heuristic') for p in extracted_poses}
    payload = {
        'file_id': file_id,
        'video_info': {'fps': fps, 'total_frames': total_frames, 'extracted_frames': len(extracted_poses)},
        'lifting_method': methods_used.pop() if len(methods_used) == 1 else 'mixed',
        'poses': extracted_poses,
        'keypoint_names': KEYPOINT_NAMES if POSEAUG_AVAILABLE else [],
        'skeleton_bones': SKELETON_BONES if POSEAUG_AVAILABLE else [],
    }
    with open(poses_file, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"🦴 姿態已儲存: {len(extracted_poses)} 幀 → {poses_file}")


def _run_analysis(file_id: str, video_file: str) -> None:
    """
    影片分析的背景工作函數，在獨立 daemon thread 中執行。
    完成後透過 _set_task 更新狀態，前端透過 /api/analyze-status/<file_id> 輪詢。
    """
    try:
        processed_video_path = os.path.join(app.config['OUTPUT_FOLDER'], f"{file_id}_processed.mp4")

        tracking_results = tennis_tracker.track_ball(video_file, output_path=processed_video_path)
        shot_results = shot_detector.detect_shots(video_file, tracking_results)
        speed_results = speed_analyzer.analyze_speed(tracking_results)

        if os.path.exists(processed_video_path):
            ensure_h264_mp4_safe(processed_video_path)

        analysis_results = _build_analysis_results(file_id, tracking_results, shot_results, speed_results)

        result_file = os.path.join(app.config['OUTPUT_FOLDER'], f"{file_id}_analysis.json")
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(analysis_results, f, ensure_ascii=False, indent=2)

        # ── 順帶提取 3D 姿態（存成 {file_id}_poses.json）──
        if POSEAUG_AVAILABLE:
            try:
                _extract_and_save_poses(file_id, video_file)
            except Exception as pose_err:
                print(f"⚠️ 姿態提取失敗（不影響主分析）: {pose_err}")

        update_metadata(file_id, {'status': 'analyzed', 'error': None})
        _set_task(file_id, 'completed')
        print(f"✅ 分析完成: {file_id}")

    except Exception as e:
        traceback.print_exc()
        update_metadata(file_id, {'status': 'failed', 'error': str(e)})
        _set_task(file_id, 'failed', str(e))
        print(f"❌ 分析失敗: {file_id} — {e}")


@app.route('/api/analyze/<file_id>', methods=['POST'])
def analyze_video(file_id):
    """
    啟動影片分析（非同步）。
    立即回傳 202，分析在背景執行緒中進行。
    前端應輪詢 /api/analyze-status/<file_id> 取得進度與結果。
    """
    if not _is_valid_uuid(file_id):
        return jsonify({'success': False, 'error': '無效的檔案 ID'}), 400

    # 若已在執行中則直接回傳，不重複啟動
    task = _get_task(file_id)
    if task['status'] == 'processing':
        return jsonify({'success': True, 'message': '分析已在進行中', 'file_id': file_id}), 202

    # 尋找影片檔案
    video_file = None
    for ext in ALLOWED_EXTENSIONS:
        p = os.path.join(app.config['UPLOAD_FOLDER'], f"{file_id}.{ext}")
        if os.path.exists(p):
            video_file = p
            break

    if not video_file:
        return jsonify({'success': False, 'error': '找不到影片檔案'}), 404

    _set_task(file_id, 'processing')
    update_metadata(file_id, {'status': 'analyzing', 'error': None})

    thread = threading.Thread(target=_run_analysis, args=(file_id, video_file), daemon=True)
    thread.start()

    return jsonify({'success': True, 'message': '分析已開始，請輪詢狀態端點', 'file_id': file_id}), 202


@app.route('/api/analyze-status/<file_id>', methods=['GET'])
def get_analyze_status(file_id):
    """
    輪詢端點：回傳目前的分析狀態。
    status 可能值：'processing' | 'completed' | 'failed' | 'unknown'
    completed 時包含完整 results，failed 時包含 error 訊息。
    """
    if not _is_valid_uuid(file_id):
        return jsonify({'error': '無效的 ID'}), 400

    task = _get_task(file_id)
    resp: dict = {'file_id': file_id, 'status': task['status']}

    if task['status'] == 'completed':
        result_file = os.path.join(app.config['OUTPUT_FOLDER'], f"{file_id}_analysis.json")
        if os.path.exists(result_file):
            with open(result_file, 'r', encoding='utf-8') as f:
                resp['results'] = json.load(f)
    elif task['status'] == 'failed':
        resp['error'] = task.get('error')

    return jsonify(resp)

@app.route('/api/results/<file_id>', methods=['GET'])
def get_results(file_id):
    """獲取分析結果 (用於結果頁面)"""
    if not _is_valid_uuid(file_id):
        return jsonify({'error': '無效的 ID'}), 400
    try:
        result_file = os.path.join(app.config['OUTPUT_FOLDER'], f"{file_id}_analysis.json")
        
        if not os.path.exists(result_file):
            return jsonify({'error': '找不到分析結果或分析仍在進行中'}), 404
        
        with open(result_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        # Enrich with metadata fields if missing
        metadata = load_metadata()
        record = metadata.get(file_id, {})
        if 'original_filename' not in results and 'original_filename' in record:
            results['original_filename'] = record['original_filename']
        if 'person_name' not in results and 'person_name' in record:
            results['person_name'] = record['person_name']

        return jsonify(results)
    
    except Exception as e:
        print(f"讀取結果失敗: {str(e)}")
        return jsonify({'error': f'讀取結果失敗: {str(e)}'}), 500

@app.route('/api/files', methods=['GET'])
def list_files_for_dropdown():
    """回傳所有已上傳/分析影片的列表，結構符合前端 FetchedResult[] 介面要求。"""
    try:
        batch_id_filter = request.args.get('batch_id')
        metadata = load_metadata()
        file_list_for_frontend = []
        
        for file_id, info in metadata.items():
            
            analysis_file_path = os.path.join(app.config['OUTPUT_FOLDER'], f"{file_id}_analysis.json")
            
            current_status = info.get('status', 'uploaded')
            status_map = {'uploaded': '處理中', 'analyzing': '處理中', 'analyzed': '完成', 'failed': '失敗'}
            frontend_status = status_map.get(current_status, '處理中')
            
            data = None
            error = info.get('error') 
            
            if frontend_status == "完成" and os.path.exists(analysis_file_path):
                try:
                    with open(analysis_file_path, 'r', encoding='utf-8') as f:
                        analysis_data = json.load(f)
                    data = {
                        "summary": analysis_data.get('summary', {}),
                        "shots": analysis_data.get('shots', {}),
                        "speed": analysis_data.get('speed', {})
                    }
                    error = None
                except Exception as e:
                    frontend_status = "失敗" 
                    error = f"讀取結果失敗: {str(e)}"

            display_name = f"{info.get('person_name', '未知球員')} - {info.get('original_filename', file_id)}"
            
            file_list_for_frontend.append({
                'fileId': file_id,
                'name': display_name, # 供前端提取人名並生成連續編號
                'status': frontend_status, 
                'data': data, 
                'error': error, 
                'fileName': info.get('original_filename', file_id), 
            })
            
        return jsonify(file_list_for_frontend)
    
    except Exception as e:
        print(f"獲取檔案列表失敗: {str(e)}")
        traceback.print_exc()
        return jsonify([]), 500

# ------------------------------------------------------------
# 🎯 新增的球員數據儀表板 API 路由
# ------------------------------------------------------------

@app.route('/api/players', methods=['GET'])
def list_unique_players():
    """回傳所有已上傳影片的唯一球員名稱列表 (用於前端下拉選單)。"""
    try:
        metadata = load_metadata()
        unique_names = set()
        
        for info in metadata.values():
            name = info.get('person_name')
            if name:
                unique_names.add(name)
                
        # 由於前端的 Axios 已經處理 URL 編碼/解碼，這裡直接使用原始人名即可
        return jsonify(sorted(list(unique_names)))
    except Exception as e:
        print(f"獲取球員列表失敗: {str(e)}")
        return jsonify([]), 500


@app.route('/api/analysis/player/<person_name>', methods=['GET'])
def get_player_analysis_history(person_name):
    """
    根據 person_name (球員姓名) 獲取該球員所有已分析影片的結果列表。
    """
    try:
        # Flask 會自動處理 URL 解碼，但以防萬一，我們使用 request.path 輔助檢查
        decoded_name = person_name 
        
        metadata = load_metadata()
        player_files = []

        for file_id, info in metadata.items():
            
            # 1. 篩選：只選擇匹配人名的記錄
            if info.get('person_name') != decoded_name:
                continue

            analysis_file_path = os.path.join(app.config['OUTPUT_FOLDER'], f"{file_id}_analysis.json")
            current_status = info.get('status', 'uploaded')
            
            # 2. 獲取結果，只回傳已完成分析的數據
            if current_status == 'analyzed' and os.path.exists(analysis_file_path):
                try:
                    with open(analysis_file_path, 'r', encoding='utf-8') as f:
                        analysis_data = json.load(f)
                    
                    # 格式化為前端所需的單一分析結果結構 (FetchedResult)
                    player_files.append({
                        'fileId': file_id,
                        'name': f"{decoded_name} - {info.get('original_filename', file_id)}",
                        'status': '完成',
                        'data': {
                            "summary": analysis_data.get('summary', {}),
                            "shots": analysis_data.get('shots', {}),
                            "speed": analysis_data.get('speed', {})
                        },
                        'error': None,
                        'fileName': info.get('original_filename', file_id),
                        'uploadTime': info.get('upload_time'), # 新增上傳時間，方便排序
                    })
                except Exception:
                    # 如果分析檔案損壞，則跳過
                    continue

        # 根據上傳時間排序（最新在上）
        player_files.sort(key=lambda x: x.get('uploadTime', '0'), reverse=True)
        
        if not player_files:
            return jsonify({'message': f'找不到 {decoded_name} 的任何分析結果'}), 404

        return jsonify(player_files)
    
    except Exception as e:
        print(f"獲取球員歷史數據失敗: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': f'後端服務器錯誤: {str(e)}'}), 500


# ------------------------------------------------------------
# 🎯 新增的刪除 API 路由 (保持不變)
# ------------------------------------------------------------

@app.route('/api/delete/<file_id>', methods=['DELETE'])
def delete_video(file_id):
    """
    根據 file_id 刪除所有相關檔案和元數據記錄。
    """
    if not _is_valid_uuid(file_id):
        return jsonify({'success': False, 'error': '無效的檔案 ID'}), 400

    # 原子地讀取並刪除 metadata 記錄，持鎖期間完成讀寫
    with _metadata_lock:
        metadata = _load_metadata_unsafe()
        if file_id not in metadata:
            return jsonify({'success': False, 'error': '找不到該檔案的元數據記錄'}), 404
        metadata.pop(file_id)
        _save_metadata_unsafe(metadata)
    
    deleted_files = []
    
    try:
        # 2. 刪除原始影片檔案 (在 uploads)
        found_original = False
        for ext in ALLOWED_EXTENSIONS:
            original_filename = f"{file_id}.{ext}"
            original_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
            if os.path.exists(original_path):
                os.remove(original_path)
                deleted_files.append(f"uploads/{original_filename}")
                found_original = True
                break
        
        # 3. 刪除處理後檔案 (在 output)
        processed_video_filename = f"{file_id}_processed.mp4"
        processed_video_path = os.path.join(app.config['OUTPUT_FOLDER'], processed_video_filename)
        if os.path.exists(processed_video_path):
            os.remove(processed_video_path)
            deleted_files.append(f"output/{processed_video_filename}")
            
        analysis_json_filename = f"{file_id}_analysis.json"
        analysis_json_path = os.path.join(app.config['OUTPUT_FOLDER'], analysis_json_filename)
        if os.path.exists(analysis_json_path):
            os.remove(analysis_json_path)
            deleted_files.append(f"output/{analysis_json_filename}")
            
        print(f"成功刪除檔案 ID: {file_id}. 刪除的文件: {deleted_files}")
        
        return jsonify({
            'success': True, 
            'message': f'檔案 {file_id} 及其所有相關數據已成功刪除。',
            'deleted_files': deleted_files
        })

    except Exception as e:
        print(f"刪除檔案時發生錯誤: {e}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'刪除部分文件時發生錯誤，但元數據已清除: {str(e)}'}), 500
        
# ------------------------------------------------------------
# 影片路由 (保持不變)
# ------------------------------------------------------------

@app.route('/api/video/<file_id>', methods=['GET'])
def get_original_video(file_id):
    """獲取原始影片"""
    if not _is_valid_uuid(file_id):
        return jsonify({'error': '無效的 ID'}), 400
    try:
        filename_with_ext = None
        for ext in ALLOWED_EXTENSIONS:
            potential_filename = f"{file_id}.{ext}"
            potential_path = os.path.join(app.config['UPLOAD_FOLDER'], potential_filename)
            if os.path.exists(potential_path):
                filename_with_ext = potential_filename
                break

        if not filename_with_ext:
            print(f"找不到原始影片: {file_id}")
            return jsonify({'error': '找不到原始影片'}), 404
        
        return send_from_directory(
            app.config['UPLOAD_FOLDER'], 
            filename_with_ext, 
            mimetype='video/*', 
            conditional=True 
        )
        
    except Exception as e:
        print(f"讀取原始影片失敗 (500): {str(e)}")
        traceback.print_exc()
        return jsonify({'error': f'讀取原始影片失敗: {str(e)}'}), 500


@app.route('/api/processed-video/<file_id>', methods=['GET'])
def get_processed_video(file_id):
    """獲取處理後的影片"""
    if not _is_valid_uuid(file_id):
        return jsonify({'error': '無效的 ID'}), 400
    try:
        processed_filename = f"{file_id}_processed.mp4"
        processed_file_path = os.path.join(app.config['OUTPUT_FOLDER'], processed_filename)
        
        if not os.path.exists(processed_file_path):
            print(f"找不到處理後影片: {processed_file_path}")
            return jsonify({'error': '找不到處理後的影片'}), 404

        return send_from_directory(
            app.config['OUTPUT_FOLDER'], 
            processed_filename, 
            mimetype='video/mp4', 
            conditional=True
        )
        
    except Exception as e:
        print(f"讀取處理後影片失敗 (500): {str(e)}")
        traceback.print_exc()
        return jsonify({'error': f'讀取處理後影片失敗: {str(e)}'}), 500


# ------------------------------------------------------------
# 🎯 3D 姿態重建 API 路由
# ------------------------------------------------------------

@app.route('/api/poseaug-status', methods=['GET'])
def get_poseaug_status():
    """檢查 PoseAug 功能狀態"""
    gan_status = poseaug_gan.get_status() if POSEAUG_GAN_AVAILABLE and poseaug_gan else {'available': False}
    return jsonify({
        'available': POSEAUG_AVAILABLE,
        'message': 'PoseAug 姿態增強功能可用' if POSEAUG_AVAILABLE else 'PoseAug 模組未載入',
        'keypoint_names': KEYPOINT_NAMES if POSEAUG_AVAILABLE else [],
        'skeleton_bones': SKELETON_BONES if POSEAUG_AVAILABLE else [],
        'gan_available': POSEAUG_GAN_AVAILABLE,
        'gan_status': gan_status,
        'videopose3d_available': False,
        'videopose3d_status': {'available': False},
    })


@app.route('/api/poseaug/sample-pose', methods=['GET'])
def get_sample_pose():
    """獲取範例姿態數據用於測試"""
    if not POSEAUG_AVAILABLE:
        return jsonify({'success': False, 'error': 'PoseAug 模組不可用'}), 503

    try:
        sample_pose = create_sample_pose()
        return jsonify({
            'success': True,
            'pose': sample_pose.tolist(),
            'keypoint_names': KEYPOINT_NAMES,
            'skeleton_bones': SKELETON_BONES
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/poseaug/augmentation-presets', methods=['GET'])
def get_augmentation_presets():
    """獲取增強預設配置"""
    if not POSEAUG_AVAILABLE:
        return jsonify({'success': False, 'error': 'PoseAug 模組不可用'}), 503

    presets = {
        'conservative': {
            'name': '保守 (Conservative)',
            'description': '輕微增強，保持姿態自然',
            'config': {
                'bl_scale_range': (0.95, 1.05),
                'ba_angle_range': (-5, 5),
                'rt_angle_range': (-10, 10),
                'pos_shift_range': (-0.02, 0.02)
            }
        },
        'moderate': {
            'name': '適中 (Moderate)',
            'description': '中等增強，適合一般訓練',
            'config': {
                'bl_scale_range': (0.9, 1.1),
                'ba_angle_range': (-15, 15),
                'rt_angle_range': (-30, 30),
                'pos_shift_range': (-0.05, 0.05)
            }
        },
        'aggressive': {
            'name': '激進 (Aggressive)',
            'description': '強力增強，增加數據多樣性',
            'config': {
                'bl_scale_range': (0.8, 1.2),
                'ba_angle_range': (-25, 25),
                'rt_angle_range': (-45, 45),
                'pos_shift_range': (-0.1, 0.1)
            }
        }
    }

    return jsonify({
        'success': True,
        'presets': presets,
        'augmentation_types': ['BL', 'BA', 'RT', 'POS'],
        'augmentation_descriptions': {
            'BL': '骨骼長度增強 (Bone Length)',
            'BA': '骨骼角度增強 (Bone Angle)',
            'RT': '旋轉增強 (Rotation)',
            'POS': '位置偏移增強 (Position)'
        }
    })


@app.route('/api/poseaug/apply', methods=['POST'])
def apply_augmentation():
    """
    應用姿態增強
    請求 body:
    {
        "pose": [[x, y, z], ...],  // 17 個關鍵點的 3D 座標
        "augmentation_types": ["BL", "BA", "RT", "POS"],  // 要應用的增強類型
        "config": {  // 可選，自定義配置
            "bl_scale_range": [0.9, 1.1],
            "ba_angle_range": [-15, 15],
            "rt_angle_range": [-30, 30],
            "pos_shift_range": [-0.05, 0.05]
        },
        "num_augmentations": 5  // 要生成的增強數量
    }
    """
    if not POSEAUG_AVAILABLE:
        return jsonify({'success': False, 'error': 'PoseAug 模組不可用'}), 503

    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': '缺少請求數據'}), 400

        # 獲取原始姿態
        pose_data = data.get('pose')
        if pose_data is None:
            # 如果沒有提供姿態，使用範例姿態
            pose = create_sample_pose()
        else:
            pose = np.array(pose_data, dtype=np.float32)

        # 驗證姿態
        validation_result = validate_pose(pose)
        if not validation_result.get('valid', False):
            issues = validation_result.get('issues', ['未知錯誤'])
            return jsonify({'success': False, 'error': f'姿態驗證失敗: {", ".join(issues)}'}), 400

        # 獲取增強類型
        aug_types = data.get('augmentation_types', ['BL', 'BA', 'RT', 'POS'])
        num_augmentations = data.get('num_augmentations', 5)

        # 獲取配置
        config_data = data.get('config', {})

        # 根據選擇的增強類型設定配置
        config = AugmentationConfig(
            bone_length_enabled='BL' in aug_types,
            bone_angle_enabled='BA' in aug_types,
            rotation_enabled='RT' in aug_types,
            translation_enabled='POS' in aug_types,
            bone_length_scale_range=tuple(config_data.get('bl_scale_range', (0.9, 1.1))),
            bone_angle_range=abs(config_data.get('ba_angle_range', [-15, 15])[1]),
            rotation_range=(
                abs(config_data.get('rt_angle_range', [-30, 30])[1]),
                abs(config_data.get('rt_angle_range', [-30, 30])[1]),
                15.0
            ),
            translation_range=abs(config_data.get('pos_shift_range', [-0.05, 0.05])[1])
        )

        # 創建增強器
        augmentor = PoseAugmentor(config)

        # 生成增強姿態
        augmented_poses = []
        augmentation_details = []

        for i in range(num_augmentations):
            # 使用 augment_pose 方法進行增強
            aug_pose = augmentor.augment_pose(pose)

            augmented_poses.append(aug_pose.tolist())
            augmentation_details.append({
                'index': i,
                'applied_augmentations': aug_types.copy()
            })

        return jsonify({
            'success': True,
            'original_pose': pose.tolist(),
            'augmented_poses': augmented_poses,
            'augmentation_details': augmentation_details,
            'num_generated': len(augmented_poses),
            'keypoint_names': KEYPOINT_NAMES,
            'skeleton_bones': SKELETON_BONES
        })

    except Exception as e:
        print(f"姿態增強錯誤: {str(e)}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'增強失敗: {str(e)}'}), 500


@app.route('/api/poseaug/extract-from-video', methods=['POST'])
def extract_pose_from_video():
    """
    從單一影片提取姿態並轉換為 3D 座標
    使用 2D 姿態估計 + 深度估計生成偽 3D 座標
    """
    if not POSEAUG_AVAILABLE:
        return jsonify({'success': False, 'error': 'PoseAug 模組不可用'}), 503

    try:
        # 檢查是否有影片上傳
        if 'video' not in request.files:
            return jsonify({'success': False, 'error': '沒有上傳影片'}), 400

        video_file = request.files['video']
        if not video_file or not video_file.filename:
            return jsonify({'success': False, 'error': '無效的影片檔案'}), 400

        # 獲取參數
        max_frames = int(request.form.get('max_frames', 30))  # 最多提取幾幀
        frame_skip = int(request.form.get('frame_skip', 5))   # 每隔幾幀提取一次

        # 儲存臨時檔案
        temp_id = str(uuid.uuid4())
        filename = secure_filename(video_file.filename)
        ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else 'mp4'
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_poseaug_{temp_id}.{ext}")
        video_file.save(temp_path)

        # 使用 PoseDetector 單例提取 2D 姿態
        from pose_detector_singleton import get_pose_detector
        detector = get_pose_detector(model_size=POSE_MODEL_SIZE)
        if detector is None:
            return jsonify({'success': False, 'error': '姿態檢測模組不可用'}), 503

        cap = None
        extracted_poses = []
        fps = 30
        total_frames = 0

        try:
            cap = cv2.VideoCapture(temp_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            frame_count = 0
            processed_count = 0

            while cap.isOpened() and processed_count < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_count % frame_skip == 0:
                    # 檢測姿態
                    poses = detector.detect_pose(frame)

                    if poses and len(poses) > 0:
                        # 取第一個檢測到的人
                        main_pose = poses[0]
                        keypoints_raw = main_pose.get('keypoints_raw')

                        if keypoints_raw is not None:
                            pose_2d = np.array(keypoints_raw)[:, :2]
                            confidence = np.array(keypoints_raw)[:, 2] if keypoints_raw.shape[1] > 2 else np.ones(17)

                            # 估計 3D 座標
                            h, w = frame.shape[:2]
                            pose_3d = estimate_3d_from_2d(pose_2d, confidence, frame.shape)
                            lifting_method = 'heuristic'

                            # YOLO 網球拍偵測
                            hand_info = None
                            if RACKET_DETECT_AVAILABLE and racket_detector:
                                try:
                                    racket_data = racket_detector.detect(frame)
                                    if racket_data:
                                        # 判斷球拍最接近哪隻手
                                        rc = np.array(racket_data['center_2d'])
                                        dist_r = np.linalg.norm(rc - pose_2d[10])
                                        dist_l = np.linalg.norm(rc - pose_2d[9])
                                        matched = 'right' if dist_r < dist_l else 'left'

                                        if matched == 'right':
                                            w3d, e3d = pose_3d[10], pose_3d[8]
                                            w2d = pose_2d[10]
                                        else:
                                            w3d, e3d = pose_3d[9], pose_3d[7]
                                            w2d = pose_2d[9]

                                        vectors_3d = compute_racket_3d_from_detection(
                                            racket_data, w2d, w3d, e3d, w, h, 0.002
                                        )
                                        hand_info = {
                                            'matched_hand': matched,
                                            'racket_dir_3d': vectors_3d['racket_dir_3d'],
                                            'palm_normal_3d': vectors_3d['palm_normal_3d'],
                                            'racket_bbox': racket_data['bbox'],
                                            'racket_conf': racket_data['confidence'],
                                        }
                                except Exception as re_err:
                                    if processed_count < 3:
                                        print(f"  [Racket ERROR] frame={frame_count}: {re_err}")

                            # 網球球體偵測
                            ball_info = None
                            try:
                                ball_detections = tennis_tracker.detect_tennis_ball(frame)
                                if ball_detections:
                                    best_ball = max(ball_detections, key=lambda d: d['confidence'])
                                    ball_info = {
                                        'center_2d': list(best_ball['center']),
                                        'bbox': list(best_ball['bbox']),
                                        'confidence': best_ball['confidence'],
                                        'size': list(best_ball['size']),
                                    }
                            except Exception:
                                pass

                            extracted_poses.append({
                                'frame_number': frame_count,
                                'timestamp': frame_count / fps if fps > 0 else 0,
                                'pose_2d': pose_2d.tolist(),
                                'pose_3d': pose_3d.tolist(),
                                'confidence': confidence.tolist(),
                                'lifting_method': lifting_method,
                                'hand_info': hand_info,
                                'ball_info': ball_info,
                            })

                    processed_count += 1
                frame_count += 1

        finally:
            # 確保釋放視頻資源
            if cap is not None:
                cap.release()
            # 強制垃圾回收以釋放檔案句柄
            import gc
            gc.collect()

        # 清理臨時檔案 (在 finally 之外，確保 cap 已釋放)
        import time
        for attempt in range(5):
            try:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                break
            except PermissionError:
                time.sleep(0.5)  # 等待檔案釋放

        if not extracted_poses:
            return jsonify({
                'success': False,
                'error': '無法從影片中檢測到姿態，請確保影片中有清晰可見的人物'
            }), 400

        # ===== 計算全局軌跡 =====
        # 用 2D 骨盆中心的像素位移 + 3D/2D 軀幹比例因子推算每幀的全局位置
        if len(extracted_poses) > 0:
            # 1. 收集每幀的 2D 骨盆中心
            pelvis_2d_list = []
            for ep in extracted_poses:
                p2d = np.array(ep['pose_2d'])
                pelvis = (p2d[11] + p2d[12]) / 2.0  # (left_hip + right_hip) / 2
                pelvis_2d_list.append(pelvis)

            # 2. 計算比例因子: 3D 軀幹長度 / 2D 軀幹長度 (像素)
            #    用第一幀作為參考
            p2d_ref = np.array(extracted_poses[0]['pose_2d'])
            p3d_ref = np.array(extracted_poses[0]['pose_3d'])

            # 2D 軀幹: 肩膀中心到臀部中心的像素距離
            shoulder_2d = (p2d_ref[5] + p2d_ref[6]) / 2.0
            hip_2d = (p2d_ref[11] + p2d_ref[12]) / 2.0
            torso_2d_len = np.linalg.norm(shoulder_2d - hip_2d)

            # 3D 軀幹: 肩膀中心到臀部中心的 3D 距離
            shoulder_3d = (p3d_ref[5] + np.array(p3d_ref[6])) / 2.0
            hip_3d = (np.array(p3d_ref[11]) + np.array(p3d_ref[12])) / 2.0
            torso_3d_len = np.linalg.norm(np.array(shoulder_3d) - np.array(hip_3d))

            # 比例: 每像素對應多少 3D 單位
            if torso_2d_len > 10:  # 避免除以零
                pixel_to_3d_scale = torso_3d_len / torso_2d_len
            else:
                pixel_to_3d_scale = 0.002  # 預設值

            # 3. 地面校正: 每幀直接把最低點移到 Y=0
            #    VideoPose3D 輸出是 root-relative (骨盆≈0)，腿部 Y 為負值
            #    對每幀，將所有關鍵點上移，讓腳踝剛好在 Y=0
            for ep in extracted_poses:
                p3d = np.array(ep['pose_3d'])
                y_min = p3d[:, 1].min()  # 該幀最低點
                p3d[:, 1] -= y_min       # 整體上移，最低點=0
                ep['pose_3d'] = p3d.tolist()

            # 4. 以第一幀為原點，計算相對位移 + 球體 3D 位置
            ref_pelvis = pelvis_2d_list[0]
            for i, ep in enumerate(extracted_poses):
                dx_pixels = pelvis_2d_list[i] - ref_pelvis
                root_x = -dx_pixels[0] * pixel_to_3d_scale
                root_z = -dx_pixels[1] * pixel_to_3d_scale
                root_y = 0.0
                ep['root_position'] = [float(root_x), float(root_y), float(root_z)]

                # 球體 2D → 3D 位置 (相對於第一幀的骨盆)
                if ep.get('ball_info'):
                    bc = np.array(ep['ball_info']['center_2d'])
                    ball_dx = -(bc[0] - ref_pelvis[0]) * pixel_to_3d_scale
                    ball_dz = -(bc[1] - ref_pelvis[1]) * pixel_to_3d_scale
                    # 球的高度: 用 2D Y 座標相對於腳踝估算
                    # 腳踝是畫面最低的身體部位，球在腳踝上方的像素距離 → 3D 高度
                    p2d = np.array(ep['pose_2d'])
                    ankle_y = max(p2d[15][1], p2d[16][1])  # 取較低的腳踝
                    ball_height_px = ankle_y - bc[1]  # 像素中球在腳踝上方多少
                    ball_y = max(0.0, ball_height_px * pixel_to_3d_scale)
                    ep['ball_info']['position_3d'] = [float(ball_dx), float(ball_y), float(ball_dz)]

        # 判斷使用的 3D 提升方法
        methods_used = set(p.get('lifting_method', 'heuristic') for p in extracted_poses)

        return jsonify({
            'success': True,
            'video_info': {
                'fps': fps,
                'total_frames': total_frames,
                'extracted_frames': len(extracted_poses)
            },
            'lifting_method': list(methods_used)[0] if len(methods_used) == 1 else 'mixed',
            'poses': extracted_poses,
            'keypoint_names': KEYPOINT_NAMES,
            'skeleton_bones': SKELETON_BONES
        })

    except Exception as e:
        print(f"影片姿態提取錯誤: {str(e)}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'處理失敗: {str(e)}'}), 500


@app.route('/api/poseaug/poses/<file_id>', methods=['GET'])
def get_saved_poses(file_id):
    """取得分析時已預先提取的 3D 姿態資料"""
    if not _is_valid_uuid(file_id):
        return jsonify({'success': False, 'error': '無效的 ID'}), 400
    poses_file = os.path.join(app.config['OUTPUT_FOLDER'], f"{file_id}_poses.json")
    if not os.path.exists(poses_file):
        return jsonify({'success': False, 'error': '尚未產生姿態資料，請重新分析'}), 404
    with open(poses_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    data['success'] = True
    return jsonify(data)


@app.route('/api/poseaug/extract-from-fileid/<file_id>', methods=['POST'])
def extract_pose_from_fileid(file_id):
    """從已上傳的影片 (by file_id) 提取姿態，供 ResultsPage 直接使用"""
    if not _is_valid_uuid(file_id):
        return jsonify({'success': False, 'error': '無效的 ID'}), 400
    if not POSEAUG_AVAILABLE:
        return jsonify({'success': False, 'error': 'PoseAug 模組不可用'}), 503

    metadata = load_metadata()
    if file_id not in metadata:
        return jsonify({'success': False, 'error': '找不到影片記錄'}), 404

    # 嘗試從 metadata 取路徑，否則自行推算（舊記錄沒有 file_path 欄位）
    video_path = metadata[file_id].get('file_path')
    if not video_path or not os.path.exists(video_path):
        original_filename = metadata[file_id].get('original_filename', '')
        ext = original_filename.rsplit('.', 1)[1].lower() if '.' in original_filename else 'mp4'
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{file_id}.{ext}")
    if not os.path.exists(video_path):
        return jsonify({'success': False, 'error': '影片檔案不存在'}), 404

    # 讀取 fps 以動態決定 frame_skip/max_frames
    _probe = cv2.VideoCapture(video_path)
    probe_fps = _probe.get(cv2.CAP_PROP_FPS) or 30
    probe_total = int(_probe.get(cv2.CAP_PROP_FRAME_COUNT))
    _probe.release()

    default_skip = max(1, round(probe_fps / 10))
    frame_skip = int(request.form.get('frame_skip', default_skip))
    max_frames = int(request.form.get('max_frames', probe_total // frame_skip + 1))

    from pose_detector_singleton import get_pose_detector
    detector = get_pose_detector(model_size=POSE_MODEL_SIZE)
    if detector is None:
        return jsonify({'success': False, 'error': '姿態檢測模組不可用'}), 503

    cap = None
    extracted_poses = []
    fps = 30
    total_frames = 0

    try:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = 0
        processed_count = 0

        while cap.isOpened() and processed_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % frame_skip == 0:
                poses = detector.detect_pose(frame)
                if poses and len(poses) > 0:
                    main_pose = poses[0]
                    keypoints_raw = main_pose.get('keypoints_raw')
                    if keypoints_raw is not None:
                        pose_2d = np.array(keypoints_raw)[:, :2]
                        confidence = np.array(keypoints_raw)[:, 2] if keypoints_raw.shape[1] > 2 else np.ones(17)
                        h, w = frame.shape[:2]
                        if VIDEOPOSE3D_AVAILABLE and videopose3d_lifter and videopose3d_lifter.weights_loaded:
                            pose_3d = videopose3d_lifter.lift(pose_2d, frame_width=w, frame_height=h, confidence=confidence)
                            lifting_method_this = 'VideoPose3D'
                        else:
                            pose_3d = estimate_3d_from_2d(pose_2d, confidence, frame.shape)
                            lifting_method_this = 'heuristic'

                        hand_info = None
                        if RACKET_DETECT_AVAILABLE and racket_detector:
                            try:
                                racket_data = racket_detector.detect(frame)
                                if racket_data:
                                    rc = np.array(racket_data['center_2d'])
                                    dist_r = np.linalg.norm(rc - pose_2d[10])
                                    dist_l = np.linalg.norm(rc - pose_2d[9])
                                    matched = 'right' if dist_r < dist_l else 'left'
                                    w3d = pose_3d[10] if matched == 'right' else pose_3d[9]
                                    e3d = pose_3d[8] if matched == 'right' else pose_3d[7]
                                    w2d = pose_2d[10] if matched == 'right' else pose_2d[9]
                                    vectors_3d = compute_racket_3d_from_detection(
                                        racket_data, w2d, w3d, e3d, w, h, 0.002
                                    )
                                    hand_info = {
                                        'matched_hand': matched,
                                        'racket_dir_3d': vectors_3d['racket_dir_3d'],
                                        'palm_normal_3d': vectors_3d['palm_normal_3d'],
                                        'racket_bbox': racket_data['bbox'],
                                        'racket_conf': racket_data['confidence'],
                                    }
                            except Exception:
                                pass

                        ball_info = None
                        try:
                            ball_detections = tennis_tracker.detect_tennis_ball(frame)
                            if ball_detections:
                                best_ball = max(ball_detections, key=lambda d: d['confidence'])
                                ball_info = {
                                    'center_2d': list(best_ball['center']),
                                    'bbox': list(best_ball['bbox']),
                                    'confidence': best_ball['confidence'],
                                    'size': list(best_ball['size']),
                                }
                        except Exception:
                            pass

                        extracted_poses.append({
                            'frame_number': frame_count,
                            'timestamp': frame_count / fps if fps > 0 else 0,
                            'pose_2d': pose_2d.tolist(),
                            'pose_3d': pose_3d.tolist(),
                            'confidence': confidence.tolist(),
                            'lifting_method': lifting_method_this,
                            'hand_info': hand_info,
                            'ball_info': ball_info,
                        })
                processed_count += 1
            frame_count += 1
    finally:
        if cap is not None:
            cap.release()

    if not extracted_poses:
        return jsonify({'success': False, 'error': '無法從影片中檢測到姿態'}), 400

    # 全局軌跡計算 (同 extract_pose_from_video)
    pelvis_2d_list = []
    for ep in extracted_poses:
        p2d = np.array(ep['pose_2d'])
        pelvis_2d_list.append((p2d[11] + p2d[12]) / 2.0)

    p2d_ref = np.array(extracted_poses[0]['pose_2d'])
    p3d_ref = np.array(extracted_poses[0]['pose_3d'])
    shoulder_2d = (p2d_ref[5] + p2d_ref[6]) / 2.0
    hip_2d = (p2d_ref[11] + p2d_ref[12]) / 2.0
    torso_2d_len = np.linalg.norm(shoulder_2d - hip_2d)
    shoulder_3d = (p3d_ref[5] + np.array(p3d_ref[6])) / 2.0
    hip_3d = (np.array(p3d_ref[11]) + np.array(p3d_ref[12])) / 2.0
    torso_3d_len = np.linalg.norm(np.array(shoulder_3d) - np.array(hip_3d))
    pixel_to_3d_scale = torso_3d_len / torso_2d_len if torso_2d_len > 10 else 0.002

    for ep in extracted_poses:
        p3d = np.array(ep['pose_3d'])
        p3d[:, 1] -= p3d[:, 1].min()
        ep['pose_3d'] = p3d.tolist()

    ref_pelvis = pelvis_2d_list[0]
    for i, ep in enumerate(extracted_poses):
        dx = pelvis_2d_list[i] - ref_pelvis
        ep['root_position'] = [float(-dx[0] * pixel_to_3d_scale), 0.0, float(-dx[1] * pixel_to_3d_scale)]
        if ep.get('ball_info'):
            bc = np.array(ep['ball_info']['center_2d'])
            p2d = np.array(ep['pose_2d'])
            ankle_y = max(p2d[15][1], p2d[16][1])
            ball_height_px = ankle_y - bc[1]
            ep['ball_info']['position_3d'] = [
                float(-(bc[0] - ref_pelvis[0]) * pixel_to_3d_scale),
                float(max(0.0, ball_height_px * pixel_to_3d_scale)),
                float(-(bc[1] - ref_pelvis[1]) * pixel_to_3d_scale),
            ]

    # 時序平滑
    _smooth_pose_sequence(extracted_poses)

    methods = {p.get('lifting_method', 'heuristic') for p in extracted_poses}
    return jsonify({
        'success': True,
        'video_info': {'fps': fps, 'total_frames': total_frames, 'extracted_frames': len(extracted_poses)},
        'lifting_method': methods.pop() if len(methods) == 1 else 'mixed',
        'poses': extracted_poses,
        'keypoint_names': KEYPOINT_NAMES,
        'skeleton_bones': SKELETON_BONES
    })


def estimate_3d_from_2d(pose_2d: np.ndarray, confidence: np.ndarray, frame_shape: tuple) -> np.ndarray:
    """
    從 2D 姿態估計偽 3D 座標。

    使用旋轉投影公式：若人體繞 Y 軸旋轉角度 θ，
    則 Z_3d ≈ X_3d × tan(θ)
    這樣每個關節的深度依照其 X 位置連續變化，避免離散的左/右分組。
    """
    height, width = frame_shape[:2]

    # 1. 歸一化到 [-1, 1]，翻轉 Y
    norm = pose_2d.copy().astype(np.float32)
    norm[:, 0] = (norm[:, 0] / width) * 2 - 1
    norm[:, 1] = -((norm[:, 1] / height) * 2 - 1)

    # 2. 以骨盆為根節點
    pelvis = (norm[11] + norm[12]) / 2.0
    norm -= pelvis

    # 3. 縮放：軀幹長度 = 0.5 單位
    shoulder_center = (norm[5] + norm[6]) / 2.0
    torso_len = float(np.linalg.norm(shoulder_center)) + 1e-6
    scale = 0.5 / torso_len
    norm *= scale

    pose_3d = np.zeros((17, 3), dtype=np.float32)
    pose_3d[:, :2] = norm

    # 4. 旋轉投影：用肩膀寬度推算旋轉角 θ
    ls_x = float(pose_3d[5, 0])
    rs_x = float(pose_3d[6, 0])
    observed_sep = abs(ls_x - rs_x)
    expected_sep = 0.4   # 正面全開時的歸一化肩寬

    cos_a = min(observed_sep / expected_sep, 1.0)
    if cos_a > 0.05:
        sin_a = (1.0 - cos_a ** 2) ** 0.5
        tan_a = min(sin_a / cos_a, 2.0)   # 限制極端側身時的放大

        # 旋轉方向：YOLO 左肩(idx5)在畫面右側（ls_x > rs_x）→ 人面向右 → sign=+1
        sign = 1.0 if ls_x >= rs_x else -1.0

        # Z = sign × X × tan(θ)：X 越偏一側，深度越大
        for i in range(17):
            if confidence[i] >= 0.2:
                pose_3d[i, 2] = sign * pose_3d[i, 0] * tan_a

    # 5. 頭部 Z 限幅（鼻子/眼睛/耳朵不應有極端深度差）
    for i in range(5):
        pose_3d[i, 2] = float(np.clip(pose_3d[i, 2], -0.12, 0.12))

    # 6. 低置信度關節深度歸零
    for i in range(17):
        if confidence[i] < 0.3:
            pose_3d[i, 2] = 0.0

    return pose_3d


@app.route('/api/poseaug/rotation-series', methods=['POST'])
def generate_rotation_series():
    """
    生成旋轉系列 - 專門用於 RT 增強
    可以生成 360° 環繞視角或自定義角度序列

    請求 body:
    {
        "pose": [[x, y, z], ...],  // 17 個關鍵點
        "mode": "full_360" | "custom" | "interval",
        "axis": "y" | "x" | "z" | "all",  // 旋轉軸
        "interval_degrees": 30,  // interval 模式下每隔多少度
        "custom_angles": [0, 45, 90, 135, 180],  // custom 模式下的角度列表
        "include_tilt": true  // 是否包含前傾後傾
    }
    """
    if not POSEAUG_AVAILABLE:
        return jsonify({'success': False, 'error': 'PoseAug 模組不可用'}), 503

    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': '缺少請求數據'}), 400

        pose_data = data.get('pose')
        if pose_data is None:
            pose = create_sample_pose()
        else:
            pose = np.array(pose_data, dtype=np.float32)

        mode = data.get('mode', 'interval')
        axis = data.get('axis', 'y')
        interval = data.get('interval_degrees', 30)
        custom_angles = data.get('custom_angles', [])
        include_tilt = data.get('include_tilt', False)

        # 根據模式生成角度列表
        if mode == 'full_360':
            # 完整 360 度，每 30 度一個
            angles = list(range(0, 360, interval))
        elif mode == 'custom':
            angles = custom_angles
        else:  # interval
            angles = list(range(0, 360, interval))

        # 創建增強器 (只啟用旋轉)
        config = AugmentationConfig(
            bone_length_enabled=False,
            bone_angle_enabled=False,
            rotation_enabled=True,
            translation_enabled=False
        )
        augmentor = PoseAugmentor(config)

        # 生成旋轉序列
        rotated_poses = []

        for angle in angles:
            # 根據軸向設定旋轉
            if axis == 'y':
                rotation = (0, angle, 0)
            elif axis == 'x':
                rotation = (angle, 0, 0)
            elif axis == 'z':
                rotation = (0, 0, angle)
            else:  # all - 組合旋轉
                rotation = (angle * 0.3, angle, angle * 0.1)

            # 應用旋轉
            rotated = augmentor._augment_rotation(pose, rotation)

            rotated_poses.append({
                'angle': angle,
                'axis': axis,
                'rotation': rotation,
                'pose': rotated.tolist()
            })

        # 如果需要包含前傾後傾
        if include_tilt:
            tilt_angles = [-30, -15, 15, 30]
            for tilt in tilt_angles:
                rotation = (tilt, 0, 0)  # X 軸旋轉 = 前傾/後傾
                rotated = augmentor._augment_rotation(pose, rotation)
                rotated_poses.append({
                    'angle': tilt,
                    'axis': 'x_tilt',
                    'rotation': rotation,
                    'pose': rotated.tolist()
                })

        return jsonify({
            'success': True,
            'mode': mode,
            'axis': axis,
            'total_rotations': len(rotated_poses),
            'angles_generated': angles,
            'rotated_poses': rotated_poses,
            'original_pose': pose.tolist()
        })

    except Exception as e:
        print(f"旋轉系列生成錯誤: {str(e)}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'生成失敗: {str(e)}'}), 500


@app.route('/api/poseaug/gan-status', methods=['GET'])
def poseaug_gan_status():
    """查詢 PoseAug GAN 模組狀態"""
    if not POSEAUG_GAN_AVAILABLE or poseaug_gan is None:
        return jsonify({
            'available': False,
            'message': 'PoseAug GAN 模組不可用'
        })
    return jsonify({
        'available': True,
        **poseaug_gan.get_status()
    })


@app.route('/api/poseaug/gan-augment', methods=['POST'])
def poseaug_gan_augment():
    """
    使用原始 PoseAug GAN 模型進行姿態增強

    請求 body:
    {
        "pose": [[x, y, z], ...],        // COCO 17 關鍵點的 3D 座標
        "num_augmentations": 10,          // 增強數量
        "return_intermediate": false,     // 是否返回 BA/BL 中間結果
        "include_rt": false,             // 是否包含 RT 旋轉 (默認關閉)
        "rt_max_angle": 15.0             // RT 最大旋轉角度
    }
    """
    if not POSEAUG_GAN_AVAILABLE or poseaug_gan is None:
        return jsonify({'success': False, 'error': 'PoseAug GAN 模組不可用'}), 503

    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': '缺少請求數據'}), 400

        pose_data = data.get('pose')
        if pose_data is None:
            return jsonify({'success': False, 'error': '缺少 pose 數據'}), 400

        pose = np.array(pose_data, dtype=np.float32)
        if pose.shape != (17, 3):
            return jsonify({'success': False, 'error': f'姿態格式錯誤: 期望 (17,3), 得到 {pose.shape}'}), 400

        num_augmentations = data.get('num_augmentations', 10)
        return_intermediate = data.get('return_intermediate', False)
        include_rt = data.get('include_rt', False)
        rt_max_angle = data.get('rt_max_angle', 15.0)

        result = poseaug_gan.augment(
            pose,
            num_augmentations=num_augmentations,
            return_intermediate=return_intermediate,
            include_rt=include_rt,
            rt_max_angle=rt_max_angle,
        )

        return jsonify({
            'success': True,
            'method': 'PoseAug GAN (CVPR 2021)',
            'weights_loaded': result['weights_loaded'],
            'original_pose': pose.tolist(),
            'augmented_poses': result['augmented_poses'],
            'augmentation_details': result['augmentation_details'],
            'original_h36m': result['original_h36m'],
            **(
                {'intermediate': result['intermediate']} if return_intermediate and 'intermediate' in result else {}
            ),
        })

    except Exception as e:
        print(f"GAN 增強錯誤: {str(e)}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'GAN 增強失敗: {str(e)}'}), 500


@app.route('/api/poseaug/gan-batch-augment', methods=['POST'])
def poseaug_gan_batch_augment():
    """
    使用 PoseAug GAN 批量增強多個姿態

    請求 body:
    {
        "poses": [[[x,y,z],...], ...],   // 多個 COCO 17 姿態
        "num_augmentations_per_pose": 5
    }
    """
    if not POSEAUG_GAN_AVAILABLE or poseaug_gan is None:
        return jsonify({'success': False, 'error': 'PoseAug GAN 模組不可用'}), 503

    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': '缺少請求數據'}), 400

        poses_data = data.get('poses', [])
        if not poses_data:
            return jsonify({'success': False, 'error': '缺少 poses 數據'}), 400

        num_aug = data.get('num_augmentations_per_pose', 5)
        include_rt = data.get('include_rt', False)
        rt_max_angle = data.get('rt_max_angle', 15.0)

        poses = [np.array(p, dtype=np.float32) for p in poses_data]

        # 批量增強，傳遞 RT 選項
        results = []
        for pose in poses:
            r = poseaug_gan.augment(pose, num_augmentations=num_aug, include_rt=include_rt, rt_max_angle=rt_max_angle)
            results.append(r)

        augmented_frames = []
        for i, result in enumerate(results):
            augmented_frames.append({
                'frame_index': i,
                'original_pose': poses[i].tolist(),
                'augmented_poses': result['augmented_poses'],
                'augmentation_details': result['augmentation_details'],
            })

        return jsonify({
            'success': True,
            'method': 'PoseAug GAN (CVPR 2021)',
            'total_frames': len(augmented_frames),
            'augmentations_per_frame': num_aug,
            'total_augmented': len(augmented_frames) * num_aug,
            'augmented_frames': augmented_frames,
        })

    except Exception as e:
        print(f"GAN 批量增強錯誤: {str(e)}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'GAN 批量增強失敗: {str(e)}'}), 500


@app.route('/api/poseaug/batch-augment-all', methods=['POST'])
def batch_augment_all_frames():
    """
    批量增強所有幀
    請求 body:
    {
        "poses": [[[x, y, z], ...], ...],  // 多個姿態 (每個姿態 17 個關鍵點)
        "augmentation_types": ["BL", "BA", "RT", "POS"],
        "num_augmentations_per_pose": 5,
        "config": { ... }  // 可選配置
    }
    """
    if not POSEAUG_AVAILABLE:
        return jsonify({'success': False, 'error': 'PoseAug 模組不可用'}), 503

    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': '缺少請求數據'}), 400

        poses_data = data.get('poses', [])
        if not poses_data:
            return jsonify({'success': False, 'error': '沒有提供姿態數據'}), 400

        aug_types = data.get('augmentation_types', ['BL', 'BA', 'RT', 'POS'])
        num_aug_per_pose = data.get('num_augmentations_per_pose', 3)
        config_data = data.get('config', {})

        # 設定增強配置
        config = AugmentationConfig(
            bone_length_enabled='BL' in aug_types,
            bone_angle_enabled='BA' in aug_types,
            rotation_enabled='RT' in aug_types,
            translation_enabled='POS' in aug_types,
            bone_length_scale_range=tuple(config_data.get('bl_scale_range', (0.9, 1.1))),
            bone_angle_range=abs(config_data.get('ba_angle_range', [-15, 15])[1]),
            rotation_range=(
                abs(config_data.get('rt_angle_range', [-30, 30])[1]),
                abs(config_data.get('rt_angle_range', [-30, 30])[1]),
                15.0
            ),
            translation_range=abs(config_data.get('pos_shift_range', [-0.05, 0.05])[1])
        )

        augmentor = PoseAugmentor(config)

        # 批量增強所有幀
        all_augmented = []

        for frame_idx, pose_data in enumerate(poses_data):
            pose = np.array(pose_data, dtype=np.float32)

            frame_augmentations = {
                'frame_index': frame_idx,
                'original_pose': pose.tolist(),
                'augmented_poses': []
            }

            for aug_idx in range(num_aug_per_pose):
                aug_pose = augmentor.augment_pose(pose)
                frame_augmentations['augmented_poses'].append(aug_pose.tolist())

            all_augmented.append(frame_augmentations)

        total_generated = len(poses_data) * num_aug_per_pose

        return jsonify({
            'success': True,
            'original_frame_count': len(poses_data),
            'augmentations_per_frame': num_aug_per_pose,
            'total_generated': total_generated,
            'augmented_frames': all_augmented,
            'applied_augmentations': aug_types
        })

    except Exception as e:
        print(f"批量增強錯誤: {str(e)}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'批量增強失敗: {str(e)}'}), 500


@app.route('/api/poseaug/batch-generate', methods=['POST'])
def batch_generate_augmentations():
    """
    批量生成增強姿態 (使用 Generator)
    請求 body:
    {
        "poses": [[[x, y, z], ...], ...],  // 多個姿態
        "num_augmentations_per_pose": 10,
        "preset": "moderate"  // 或自定義 config
    }
    """
    if not POSEAUG_AVAILABLE:
        return jsonify({'success': False, 'error': 'PoseAug 模組不可用'}), 503

    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': '缺少請求數據'}), 400

        poses_data = data.get('poses', [])
        num_aug = data.get('num_augmentations_per_pose', 10)
        preset = data.get('preset', 'moderate')

        # 如果沒有提供姿態，使用範例
        if not poses_data:
            poses_data = [create_sample_pose().tolist()]

        poses = np.array(poses_data, dtype=np.float32)

        # 根據預設選擇配置
        preset_configs = {
            'conservative': AugmentationConfig(
                bl_scale_range=(0.95, 1.05),
                ba_angle_range=(-5, 5),
                rt_angle_range=(-10, 10),
                pos_shift_range=(-0.02, 0.02)
            ),
            'moderate': AugmentationConfig(
                bl_scale_range=(0.9, 1.1),
                ba_angle_range=(-15, 15),
                rt_angle_range=(-30, 30),
                pos_shift_range=(-0.05, 0.05)
            ),
            'aggressive': AugmentationConfig(
                bl_scale_range=(0.8, 1.2),
                ba_angle_range=(-25, 25),
                rt_angle_range=(-45, 45),
                pos_shift_range=(-0.1, 0.1)
            )
        }

        config = preset_configs.get(preset, preset_configs['moderate'])

        # 自定義配置覆蓋
        if 'config' in data:
            config_data = data['config']
            config = AugmentationConfig(
                bl_scale_range=tuple(config_data.get('bl_scale_range', config.bl_scale_range)),
                ba_angle_range=tuple(config_data.get('ba_angle_range', config.ba_angle_range)),
                rt_angle_range=tuple(config_data.get('rt_angle_range', config.rt_angle_range)),
                pos_shift_range=tuple(config_data.get('pos_shift_range', config.pos_shift_range))
            )

        # 創建生成器
        generator = PoseAugmentationGenerator(config)
        augmented_dataset = generator.generate_augmented_dataset(poses, num_aug)

        return jsonify({
            'success': True,
            'original_count': len(poses),
            'augmented_count': len(augmented_dataset),
            'augmented_poses': augmented_dataset.tolist(),
            'config_used': {
                'bl_scale_range': config.bl_scale_range,
                'ba_angle_range': config.ba_angle_range,
                'rt_angle_range': config.rt_angle_range,
                'pos_shift_range': config.pos_shift_range
            }
        })

    except Exception as e:
        print(f"批量增強錯誤: {str(e)}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'批量增強失敗: {str(e)}'}), 500


# =========================================================
# 補充缺失路由
# =========================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """健康檢查端點，前端啟動時用於確認後端是否在線。"""
    return jsonify({'status': 'ok', 'timestamp': datetime.now().isoformat()})


@app.route('/api/multi-upload', methods=['POST'])
def multi_upload():
    """
    批次上傳多個影片（可屬於同一球員或不同球員）。
    每個檔案以 video_0, video_1, ... 為 key 上傳；
    對應的球員名稱以 person_name_0, person_name_1, ... 傳入。
    回傳 batch_id 供後續呼叫 /api/analyze-batch/<batch_id>。
    """
    if not request.files:
        return jsonify({'success': False, 'error': '沒有上傳任何檔案'}), 400

    batch_id = str(uuid.uuid4())
    results = []

    with _metadata_lock:
        metadata = _load_metadata_unsafe()

        index = 0
        while True:
            file_key = f'video_{index}'
            if file_key not in request.files:
                break

            file = request.files[file_key]
            person_name = request.form.get(f'person_name_{index}') \
                          or request.form.get('person_name', '未命名球員')

            if not file or not file.filename or not allowed_file(file.filename):
                results.append({'index': index, 'success': False, 'error': '不支援的格式或空檔案'})
                index += 1
                continue

            file_id = str(uuid.uuid4())
            filename = secure_filename(file.filename)
            ext = filename.rsplit('.', 1)[1].lower()
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{file_id}.{ext}")
            file.save(save_path)

            metadata[file_id] = {
                'person_name': person_name,
                'original_filename': filename,
                'upload_time': datetime.now().isoformat(),
                'status': 'uploaded',
                'batch_id': batch_id,
            }
            results.append({'index': index, 'success': True, 'file_id': file_id,
                            'filename': filename, 'person_name': person_name})
            index += 1

        if not any(r['success'] for r in results):
            return jsonify({'success': False, 'error': '所有檔案上傳失敗'}), 400

        # 記錄 batch 本身
        metadata[batch_id] = {
            'type': 'batch',
            'upload_time': datetime.now().isoformat(),
            'status': 'uploaded',
            'file_ids': [r['file_id'] for r in results if r.get('success')],
        }
        _save_metadata_unsafe(metadata)

    return jsonify({'success': True, 'batchId': batch_id, 'results': results})


def _run_batch_analysis(batch_id: str, file_ids: list) -> None:
    """批次分析的背景工作函數，依序對每個 file_id 執行分析。"""
    for file_id in file_ids:
        # 找到影片
        video_file = None
        for ext in ALLOWED_EXTENSIONS:
            p = os.path.join(app.config['UPLOAD_FOLDER'], f"{file_id}.{ext}")
            if os.path.exists(p):
                video_file = p
                break
        if not video_file:
            update_metadata(file_id, {'status': 'failed', 'error': '找不到影片檔案'})
            _set_task(file_id, 'failed', '找不到影片檔案')
            continue
        _set_task(file_id, 'processing')
        _run_analysis(file_id, video_file)   # 複用單一影片分析 worker

    # 更新 batch 本身的狀態
    update_metadata(batch_id, {'status': 'analyzed'})
    _set_task(batch_id, 'completed')
    print(f"✅ 批次分析完成: {batch_id}")


@app.route('/api/analyze-batch/<batch_id>', methods=['POST'])
def analyze_batch(batch_id):
    """啟動批次影片分析（非同步），立即回傳 202。"""
    if not _is_valid_uuid(batch_id):
        return jsonify({'success': False, 'error': '無效的 batch ID'}), 400

    task = _get_task(batch_id)
    if task['status'] == 'processing':
        return jsonify({'success': True, 'message': '批次分析已在進行中', 'batch_id': batch_id}), 202

    with _metadata_lock:
        metadata = _load_metadata_unsafe()
        if batch_id not in metadata:
            return jsonify({'success': False, 'error': '找不到批次記錄'}), 404
        batch_info = metadata[batch_id]
        if batch_info.get('type') != 'batch':
            return jsonify({'success': False, 'error': '此 ID 不是批次上傳'}), 400
        file_ids = list(batch_info.get('file_ids', []))
        metadata[batch_id]['status'] = 'analyzing'
        _save_metadata_unsafe(metadata)

    if not file_ids:
        return jsonify({'success': False, 'error': '批次中沒有任何影片'}), 400

    _set_task(batch_id, 'processing')
    thread = threading.Thread(
        target=_run_batch_analysis, args=(batch_id, file_ids), daemon=True
    )
    thread.start()

    return jsonify({'success': True, 'message': '批次分析已開始', 'batch_id': batch_id}), 202


@app.route('/api/batch-results/<batch_id>', methods=['GET'])
def get_batch_results(batch_id):
    """
    取得批次分析結果。
    回傳 batch 內每個 file_id 的分析摘要；
    若某影片尚未完成分析，其 status 欄位會如實呈現。
    """
    if not _is_valid_uuid(batch_id):
        return jsonify({'error': '無效的 ID'}), 400

    with _metadata_lock:
        metadata = _load_metadata_unsafe()

    if batch_id not in metadata:
        return jsonify({'error': '找不到批次記錄'}), 404

    batch_info = metadata[batch_id]
    file_ids = batch_info.get('file_ids', [])

    individual_results = []
    for file_id in file_ids:
        info = metadata.get(file_id, {})
        result_file = os.path.join(app.config['OUTPUT_FOLDER'], f"{file_id}_analysis.json")
        entry: dict = {
            'fileId': file_id,
            'personName': info.get('person_name', '未知球員'),
            'fileName': info.get('original_filename', file_id),
            'status': info.get('status', 'unknown'),
        }
        if info.get('status') == 'analyzed' and os.path.exists(result_file):
            try:
                with open(result_file, 'r', encoding='utf-8') as f:
                    analysis = json.load(f)
                entry['summary'] = analysis.get('summary', {})
                entry['speed'] = analysis.get('speed', {})
                entry['shots'] = {
                    k: v for k, v in analysis.get('shots', {}).items()
                    if k != 'shots'   # 排除大型陣列，只送摘要欄位
                }
            except Exception:
                entry['status'] = 'failed'
        elif info.get('status') == 'failed':
            entry['error'] = info.get('error')

        individual_results.append(entry)

    return jsonify({
        'batchId': batch_id,
        'personName': batch_info.get('person_name', ''),
        'results': individual_results,
    })


if __name__ == '__main__':
    print("=====================================================")
    print("啟動 Smart Tennis 後端服務...")
    print(f"上傳目錄 (uploads): {UPLOAD_FOLDER}")
    print(f"輸出目錄 (output): {OUTPUT_FOLDER}")
    print(f"元數據檔案: {METADATA_FILE}")
    print(f"姿態辨識: {'已啟用 (YOLO11' + POSE_MODEL_SIZE + '-pose)' if USE_POSE else '已停用'}")
    print(f"PoseAug 姿態增強: {'已啟用' if POSEAUG_AVAILABLE else '未啟用'}")
    print(f"PoseAug GAN: {'已啟用' if POSEAUG_GAN_AVAILABLE else '未啟用'}")
    print("伺服器地址: http://localhost:5000")
    print("=====================================================")
    app.run(debug=True, host='0.0.0.0', port=5000)