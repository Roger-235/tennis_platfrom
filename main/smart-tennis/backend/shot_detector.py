"""
擊球檢測模組 - 整合姿態辨識的完整版本
使用 YOLO11-Pose 進行人體姿態分析，結合球軌跡進行擊球檢測
"""
import cv2
import numpy as np
from collections import deque
import math
import os

# 使用單例管理器，避免多次重複載入 YOLO Pose 模型
try:
    from pose_detector_singleton import get_pose_detector
    POSE_AVAILABLE = True
except ImportError:
    POSE_AVAILABLE = False
    print("⚠️ 姿態檢測模組不可用，將使用簡化版擊球檢測")


class ShotDetector:
    """
    擊球檢測器 - 結合姿態辨識和球軌跡分析
    """

    def __init__(self, use_pose=True, pose_model_size='l'):
        """
        初始化擊球檢測器

        Args:
            use_pose: 是否使用姿態辨識 (需要 GPU 支援)
            pose_model_size: 姿態模型大小 ('n', 's', 'm', 'l', 'x')
        """
        self.use_pose = use_pose and POSE_AVAILABLE
        self.pose_detector = None

        # 檢測參數
        self.swing_threshold = 0.3
        self.shot_window = 30  # 擊球間隔最小幀數
        self.velocity_spike_ratio = 1.5  # 速度突增比例

        # 取得 PoseDetector 單例
        if self.use_pose:
            try:
                print(f"🏃 取得姿態辨識 singleton (YOLO11{pose_model_size}-pose)...")
                self.pose_detector = get_pose_detector(model_size=pose_model_size)
                if self.pose_detector is None:
                    raise RuntimeError("PoseDetector 初始化失敗")
                print("✅ 姿態辨識已啟用")
            except Exception as e:
                print(f"⚠️ 姿態辨識初始化失敗: {e}")
                print("   將使用簡化版擊球檢測")
                self.use_pose = False
                self.pose_detector = None
        else:
            print("⚠️ 使用簡化的擊球檢測（不依賴姿態辨識）")

        # 姿態歷史記錄
        self.pose_history = deque(maxlen=60)

        # 攝影機方位：'left'=左後方, 'right'=右後方, 'front'=正面/側面, None=未知
        self.camera_side = None
        # 側面/正面朝鏡頭時球員朝向：'facing_left'=球員朝畫面左, 'facing_right'=球員朝畫面右
        self.player_facing = None

    def detect_shots(self, video_path, tracking_results, dominant_hand='right'):
        """
        檢測影片中的擊球動作

        Args:
            video_path: 影片路徑
            tracking_results: 網球追蹤結果

        Returns:
            dict: 擊球檢測結果，包含姿態分析數據
        """
        print("開始檢測擊球動作...")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"無法開啟影片: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 收集姿態數據 (如果啟用)
        pose_data_all = []
        pose_analysis_summary = {
            'avg_body_rotation': 0.0,
            'avg_arm_extension': 0.0,
            'avg_knee_bend': 0.0,
            'avg_balance_score': 0.0,
            'dominant_side': None,
            'pose_detected_frames': 0
        }

        if self.use_pose and self.pose_detector:
            print("📊 正在進行姿態分析...")
            frame_count = 0
            rotations = []
            extensions = []
            knee_bends = []
            balance_scores = []
            side_votes = {'left': 0, 'right': 0}

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # 每隔幾幀做一次姿態檢測 (節省計算資源)
                if frame_count % 3 == 0:
                    poses = self.pose_detector.detect_pose(frame)

                    if poses:
                        pose = poses[0]  # 取主要人物
                        analysis = self.pose_detector.analyze_tennis_pose(pose, frame_height)

                        pose_data_all.append({
                            'frame': frame_count,
                            'timestamp': frame_count / fps,
                            'pose': pose,
                            'analysis': analysis
                        })

                        # 收集統計數據
                        if analysis.get('body_rotation'):
                            rotations.append(abs(analysis['body_rotation']))
                        if analysis.get('arm_extension'):
                            extensions.append(analysis['arm_extension'])
                        if analysis.get('knee_bend'):
                            knee_bends.append(analysis['knee_bend'])
                        if analysis.get('balance_score'):
                            balance_scores.append(analysis['balance_score'])
                        if analysis.get('dominant_side'):
                            side_votes[analysis['dominant_side']] += 1

                        self.pose_history.append(poses)

                frame_count += 1

                # 進度顯示
                if frame_count % 100 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"   姿態分析進度: {progress:.1f}%")

            # 計算姿態統計
            pose_analysis_summary['pose_detected_frames'] = len(pose_data_all)
            if rotations:
                pose_analysis_summary['avg_body_rotation'] = round(np.mean(rotations), 2)
            if extensions:
                pose_analysis_summary['avg_arm_extension'] = round(np.mean(extensions), 2)
            if knee_bends:
                pose_analysis_summary['avg_knee_bend'] = round(np.mean(knee_bends), 2)
            if balance_scores:
                pose_analysis_summary['avg_balance_score'] = round(np.mean(balance_scores), 2)
            if side_votes['left'] > 0 or side_votes['right'] > 0:
                pose_analysis_summary['dominant_side'] = 'left' if side_votes['left'] > side_votes['right'] else 'right'

            print(f"✅ 姿態分析完成，共分析 {len(pose_data_all)} 幀")

            # 重置影片位置
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        cap.release()

        # 保存 pose_data_all 供外部（speed_analyzer）使用
        self.last_pose_data = pose_data_all

        # 自動偵測攝影機方位
        self.camera_side = None
        self.player_facing = None
        if pose_data_all:
            self.camera_side = self._detect_camera_side(pose_data_all)

        if self.use_pose and pose_data_all:
            # 以姿態手腕速度為主要擊球次數基準
            shots = self.detect_shots_from_pose(pose_data_all, fps, dominant_hand, tracking_results)
        else:
            # 無姿態時才退回球軌跡偵測
            shots = self.detect_shots_from_ball_trajectory(tracking_results, fps, dominant_hand)

        # 計算擊球指標
        hit_metrics = self.calculate_hit_metrics(shots, tracking_results, frame_height, pose_data_all)

        print(f"✅ 檢測完成，找到 {len(shots)} 次擊球")

        return {
            'shots': shots,
            'total_shots': len(shots),
            'forehand_count': len([s for s in shots if s['type'] == 'forehand']),
            'backhand_count': len([s for s in shots if s['type'] == 'backhand']),
            'ball_confirmed_count': len([s for s in shots if s.get('ball_confirmed')]),
            'air_swing_count': len([s for s in shots if s.get('ball_confirmed') is False]),
            'average_hit_height': hit_metrics['average_hit_height'],
            'average_hit_angle': hit_metrics['average_hit_angle'],
            'pose_analysis': pose_analysis_summary,
            'pose_available': self.use_pose,
            'camera_side': self.camera_side,
            'player_facing': self.player_facing,
        }

    def detect_shots_from_ball_trajectory(self, tracking_results, fps, dominant_hand='right'):
        """基於網球軌跡檢測擊球點"""
        shots = []
        ball_positions = tracking_results.get('ball_positions', [])

        if len(ball_positions) < 10:
            return shots

        # 計算網球速度和方向變化
        velocities = []
        for i in range(1, len(ball_positions)):
            prev_frame = ball_positions[i-1]
            curr_frame = ball_positions[i]

            if prev_frame.get('detections') and curr_frame.get('detections'):
                prev_pos = prev_frame['detections'][0]['center']
                curr_pos = curr_frame['detections'][0]['center']

                dx = curr_pos[0] - prev_pos[0]
                dy = curr_pos[1] - prev_pos[1]
                distance = math.sqrt(dx**2 + dy**2)

                frame_diff = curr_frame['frame_number'] - prev_frame['frame_number']
                if frame_diff > 0:
                    velocity = distance / frame_diff
                    velocities.append({
                        'frame': curr_frame['frame_number'],
                        'velocity': velocity,
                        'position': curr_pos,
                        'direction': (dx, dy)
                    })

        # 檢測速度突變（擊球點）
        for i in range(2, len(velocities) - 2):
            current_vel = velocities[i]['velocity']
            prev_vel = velocities[i-1]['velocity']
            next_vel = velocities[i+1]['velocity']

            # 速度突然增加 = 擊球
            if (current_vel > prev_vel * self.velocity_spike_ratio and
                current_vel > 20 and
                next_vel > current_vel * 0.7):

                # 傳入擊球前一幀速度，用來判斷球的來向（飛來方向）
                shot_type = self.classify_shot_simple(velocities[i], velocities[i-1], dominant_hand)

                shots.append({
                    'frame': velocities[i]['frame'],
                    'timestamp': velocities[i]['frame'] / fps,
                    'type': shot_type,
                    'side': dominant_hand if shot_type == 'forehand' else ('left' if dominant_hand == 'right' else 'right'),
                    'confidence': min(current_vel / 100, 1.0),
                    'ball_contact_frame': velocities[i]['frame'],
                    'swing_velocity': current_vel,
                    'direction': velocities[i]['direction'],
                    'ball_position': velocities[i]['position']
                })

        return self.filter_duplicate_shots(shots, fps=fps)

    def classify_shot_simple(self, curr_velocity, prev_velocity, dominant_hand='right'):
        """
        基於球飛來方向判斷正反手。
        使用擊球前的方向（approach direction），而非擊球後的方向。

        原理（以底線後方相機為例，螢幕右 = 球員右側）：
          - prev_dx > 0（球向右移動，往玩家右側飛去）→ 右手正手
          - prev_dx < 0（球向左移動，往玩家左側飛去）→ 右手反手
        """
        prev_dx = prev_velocity['direction'][0]
        prev_dy = prev_velocity['direction'][1]
        curr_dx = curr_velocity['direction'][0]

        # 計算橫向分量比例，橫向不明顯時（如高吊球）較難判斷
        total_prev = math.sqrt(prev_dx ** 2 + prev_dy ** 2)
        horizontal_ratio = abs(prev_dx) / total_prev if total_prev > 1e-6 else 0

        if horizontal_ratio >= 0.25:
            ball_from_right = prev_dx < 0
        else:
            ball_from_right = curr_dx > 0

        if dominant_hand == 'right':
            return 'forehand' if ball_from_right else 'backhand'
        else:
            return 'forehand' if not ball_from_right else 'backhand'

    def enhance_shots_with_pose(self, shots, pose_data_all, fps, dominant_hand='right', tracking_results=None):
        """
        使用姿態數據增強擊球分類。

        分類邏輯（優先序）：
          1. 球的 x 位置相對於玩家身體中心（最可靠，適用底線後方鏡頭）
          2. body_rotation 備用（當球位置查不到時）
        """
        if not pose_data_all:
            return shots

        # 建立 frame → 球位置的快查表
        ball_pos_map = {}
        if tracking_results:
            for frame_data in tracking_results.get('ball_positions', []):
                if frame_data.get('detections'):
                    ball_pos_map[frame_data['frame_number']] = frame_data['detections'][0]['center']

        enhanced_shots = []

        for shot in shots:
            shot_frame = shot['frame']

            # 找最接近擊球時刻的姿態數據（10幀內）
            closest_pose = min(
                (pd for pd in pose_data_all if abs(pd['frame'] - shot_frame) < 10),
                key=lambda pd: abs(pd['frame'] - shot_frame),
                default=None
            )

            if closest_pose:
                analysis = closest_pose['analysis']
                kpts = closest_pose['pose']['keypoints']

                # --- 方法 1：球相對身體中心 ---
                body_center_x = None
                for side_pair in [('left_hip', 'right_hip'), ('left_shoulder', 'right_shoulder')]:
                    lk, rk = side_pair
                    if kpts.get(lk, {}).get('visible') and kpts.get(rk, {}).get('visible'):
                        body_center_x = (kpts[lk]['x'] + kpts[rk]['x']) / 2
                        break

                # 在擊球幀 ±5 幀內找球的位置
                ball_x = None
                for offset in range(-5, 6):
                    candidate = ball_pos_map.get(shot_frame + offset)
                    if candidate is not None:
                        ball_x = candidate[0]
                        break

                if body_center_x is not None and ball_x is not None:
                    ball_left = ball_x < body_center_x
                    camera = self.camera_side or 'left'
                    if camera == 'front':
                        if self.player_facing == 'facing_right':
                            hit_forehand = not ball_left
                        else:
                            hit_forehand = ball_left
                    else:
                        hit_forehand = ball_left if camera == 'left' else not ball_left
                    if dominant_hand != 'right':
                        hit_forehand = not hit_forehand
                    shot['type'] = 'forehand' if hit_forehand else 'backhand'
                else:
                    # --- 方法 2：body_rotation 備用 ---
                    rotation = analysis.get('body_rotation', 0)
                    if abs(rotation) > 15:
                        if dominant_hand == 'right':
                            shot['type'] = 'forehand' if rotation > 0 else 'backhand'
                        else:
                            shot['type'] = 'forehand' if rotation < 0 else 'backhand'

                shot['side'] = (
                    dominant_hand if shot['type'] == 'forehand'
                    else ('left' if dominant_hand == 'right' else 'right')
                )

                shot['pose_analysis'] = {
                    'body_rotation': analysis.get('body_rotation', 0),
                    'arm_extension': analysis.get('arm_extension', 0),
                    'wrist_height': analysis.get('wrist_height', 0),
                    'balance_score': analysis.get('balance_score', 0),
                    'swing_angle': analysis.get('swing_angle', 0)
                }
                shot['pose_score'] = self.calculate_pose_score(analysis)

            enhanced_shots.append(shot)

        return enhanced_shots

    def calculate_pose_score(self, analysis):
        """計算姿態評分 (0-100)"""
        score = 50  # 基礎分

        # 身體旋轉 (適度旋轉加分)
        rotation = abs(analysis.get('body_rotation', 0))
        if 15 <= rotation <= 45:
            score += 15
        elif 10 <= rotation <= 60:
            score += 10

        # 手臂伸展 (適度伸展加分)
        extension = analysis.get('arm_extension', 0)
        if 0.7 <= extension <= 1.2:
            score += 15
        elif 0.5 <= extension <= 1.4:
            score += 10

        # 平衡分數
        balance = analysis.get('balance_score', 0)
        score += balance * 0.2  # 最高加 20 分

        return min(100, max(0, round(score, 1)))

    def detect_shots_from_pose(self, pose_data_all, fps, dominant_hand='right', tracking_results=None):
        """
        用姿態關鍵點的手腕速度偵測揮拍動作。
        在球追蹤失敗（shots=0）時作為 fallback。
        """
        if len(pose_data_all) < 5:
            return []

        pose_sorted = sorted(pose_data_all, key=lambda pd: pd['frame'])
        wrist_key = f'{dominant_hand}_wrist'

        # 計算地板高度（像素 y 座標）：用球員腳踝 y 的中位數
        ankle_ys = []
        for pd in pose_sorted:
            kpts = pd['pose']['keypoints']
            for ank_key in ('left_ankle', 'right_ankle'):
                ank = kpts.get(ank_key, {})
                if ank.get('visible') and ank.get('y') is not None:
                    ankle_ys.append(ank['y'])
        floor_y = float(np.median(ankle_ys)) if len(ankle_ys) >= 5 else None

        # 建立 frame → 球位置表，過濾掉地板上的球
        ball_pos_map = {}
        rejected_ground = 0
        if tracking_results:
            for frame_data in tracking_results.get('ball_positions', []):
                if not frame_data.get('detections'):
                    continue
                det = frame_data['detections'][0]
                ball_x, ball_y = det['center']
                ball_h = det.get('size', (0, 0))[1]
                # 球中心必須在腳踝高度之上（減去半個球半徑作容錯）
                if floor_y is not None and ball_y > floor_y - ball_h * 0.3:
                    rejected_ground += 1
                    continue
                ball_pos_map[frame_data['frame_number']] = (ball_x, ball_y)

        # 靜止球過濾：在 ±15 幀窗口內位移 < 8px 的偵測點視為落地靜止球。
        # 補充地板高度過濾的盲區（地板估算偏差、球慢滾等情況）。
        if len(ball_pos_map) > 10:
            _STAT_WIN = 15    # 每側幀數（total 0.5s @60fps）
            _STAT_THR = 8     # px：窗口內最大位移低於此值 → 靜止
            _sorted_f = sorted(ball_pos_map.keys())
            _to_remove = set()
            for _f in _sorted_f:
                _cx, _cy = ball_pos_map[_f]
                _nbrs = [ball_pos_map[_ff]
                         for _ff in _sorted_f
                         if 0 < abs(_ff - _f) <= _STAT_WIN]
                if len(_nbrs) >= 5:
                    _xs = [_cx] + [n[0] for n in _nbrs]
                    _ys = [_cy] + [n[1] for n in _nbrs]
                    if max(_xs) - min(_xs) < _STAT_THR and max(_ys) - min(_ys) < _STAT_THR:
                        _to_remove.add(_f)
            rejected_stationary = len(_to_remove)
            for _f in _to_remove:
                del ball_pos_map[_f]
        else:
            rejected_stationary = 0

        if floor_y is not None or rejected_stationary:
            print(f"[PoseShot] 地板高度={floor_y:.0f}px, 排除地面球={rejected_ground} 幀, 排除靜止球={rejected_stationary} 幀")

        # 計算手腕速度：優先用慣用手，不可見時以另一手代替。
        # 這樣在慣用手被遮擋時也能偵測到揮拍。
        other_wrist_key = ('left_wrist' if dominant_hand == 'right' else 'right_wrist')

        def _wrist_vel(prev_pd, curr_pd, fd):
            """回傳 (速度, 以哪隻手腕計算)，兩手都不可見時回傳 None。"""
            def vel_from(key):
                pw = prev_pd['pose']['keypoints'].get(key, {})
                cw = curr_pd['pose']['keypoints'].get(key, {})
                if pw.get('visible') and cw.get('visible'):
                    return math.sqrt((cw['x']-pw['x'])**2 + (cw['y']-pw['y'])**2) / fd
                return None
            dom_v = vel_from(wrist_key)
            oth_v = vel_from(other_wrist_key)
            if dom_v is not None and oth_v is not None:
                return max(dom_v, oth_v)
            return dom_v if dom_v is not None else oth_v

        wrist_vels = []
        for i in range(1, len(pose_sorted)):
            prev_pd = pose_sorted[i - 1]
            curr_pd = pose_sorted[i]
            frame_diff = curr_pd['frame'] - prev_pd['frame']
            if frame_diff <= 0:
                continue
            vel = _wrist_vel(prev_pd, curr_pd, frame_diff)
            if vel is None:
                continue
            wrist_vels.append({'frame': curr_pd['frame'], 'velocity': vel, 'pose_data': curr_pd})

        if len(wrist_vels) < 5:
            return []

        # 預計算所有 pose 幀的 body_cx，供分類使用（球場位置訊號）
        def _body_cx_from_kpts(kpts):
            for lk, rk in [('left_hip', 'right_hip'), ('left_shoulder', 'right_shoulder')]:
                lp, rp = kpts.get(lk, {}), kpts.get(rk, {})
                if lp.get('visible') and rp.get('visible'):
                    return (lp['x'] + rp['x']) / 2
            return None
        all_body_cx = [c for pd in pose_sorted
                       if (c := _body_cx_from_kpts(pd['pose']['keypoints'])) is not None]
        body_cx_median = float(np.median(all_body_cx)) if all_body_cx else None
        body_cx_std    = float(np.std(all_body_cx))    if len(all_body_cx) > 1 else 1.0

        # 動態閾值：先過濾追蹤跳點（> 500 px/frame）
        all_v = [v['velocity'] for v in wrist_vels]
        clean_v = [v for v in all_v if v <= 500] or all_v

        def build_segments(thresh):
            segs, cur = [], []
            for i, v in enumerate(wrist_vels):
                if v['velocity'] > thresh:
                    cur.append(i)
                elif cur:
                    segs.append(cur); cur = []
            if cur:
                segs.append(cur)
            # 段長 >= 1 即可：遠距拍攝時手腕位移小，揮拍往往只有 1 個採樣點超過閾值。
            # 閾值本身已是 mean+2σ，單幀超過就具統計顯著性。
            return [s for s in segs if len(s) >= 1]

        # 擊球前後 0.25 秒內找最近的球位置
        ball_search_window = int(0.25 * fps)
        def nearest_ball(frame_no):
            for offset in range(ball_search_window + 1):
                for f in (frame_no - offset, frame_no + offset):
                    if f in ball_pos_map:
                        return ball_pos_map[f]
            return None

        # 球靠近手腕的距離門檻：小於這個距離才算「確認擊到球」，大於則視為空揮
        ball_hit_distance = 200.0

        # 主閾值：mean + 2σ（minimum 8 px/frame，允許遠距拍攝的低像素位移）
        threshold = max(float(np.mean(clean_v)) + 2.0 * float(np.std(clean_v)), 8.0)
        segments = build_segments(threshold)
        threshold_source = 'mean+2σ'

        # 當主閾值偏高（>15px），依序嘗試兩種降閾策略：
        # 1. 穩健重算：排除追蹤跳點（>60px/frame）後重算 mean+2σ。
        #    若穩健估計後段數 ≥ 5 → 結構足夠，直接使用。
        # 2. p70 fallback：穩健段數 < 5（訊號稀疏）時，再降到 70th percentile。
        if threshold > 15.0 and len(clean_v) >= 5:
            clean_v_robust = [v for v in clean_v if v <= 60.0]
            if len(clean_v_robust) >= 5:
                robust_thresh = max(float(np.mean(clean_v_robust)) + 2.0 * float(np.std(clean_v_robust)), 8.0)
                if robust_thresh < threshold:
                    threshold = robust_thresh
                    threshold_source = 'robust'
                    segments = build_segments(threshold)
            if len(segments) < 5:
                p70 = float(np.percentile(clean_v, 70))
                fb_threshold = max(p70, 8.0)
                if fb_threshold < threshold:
                    threshold = fb_threshold
                    threshold_source = 'p70-fallback'
                    segments = build_segments(threshold)

        shots = []
        confirmed_count = 0
        air_swing_count = 0
        for seg in segments:
            peak_idx = max(seg, key=lambda j: wrist_vels[j]['velocity'])
            curr = wrist_vels[peak_idx]

            pd = curr['pose_data']
            kpts = pd['pose']['keypoints']
            analysis = pd['analysis']
            wrist = kpts.get(wrist_key, {})

            # 計算 backswing 手腕偏移量（相對於同一幀的身體中心）：
            # 因為球員可能在奔跑，不能用舊幀的手腕 x 去比較當前幀的 body_cx。
            # 改用「wrist_x - body_cx」（均在同一幀量測），讓位移量已正規化。
            # 往段開始前最多 3 幀找到第一個可見手腕即停，找不到才退回段起始幀。
            def _bs_body_cx(kpts_dict):
                for lk, rk in [('left_hip', 'right_hip'), ('left_shoulder', 'right_shoulder')]:
                    lp = kpts_dict.get(lk, {}); rp = kpts_dict.get(rk, {})
                    if lp.get('visible') and rp.get('visible'):
                        return (lp['x'] + rp['x']) / 2
                return None

            # 取最近可見幀的手腕偏移量（引拍終點距段起始最近）
            backswing_wrist_offset = None  # positive = wrist right of body, negative = left
            look_back = min(8, seg[0])
            for lb in range(1, look_back + 1):
                bs_kpts = wrist_vels[seg[0] - lb]['pose_data']['pose']['keypoints']
                bs_wrist = bs_kpts.get(wrist_key, {})
                if bs_wrist.get('visible') and bs_wrist.get('x') is not None:
                    bs_cx = _bs_body_cx(bs_kpts)
                    if bs_cx is not None:
                        backswing_wrist_offset = bs_wrist['x'] - bs_cx
                        break
            if backswing_wrist_offset is None:
                bs_kpts = wrist_vels[seg[0]]['pose_data']['pose']['keypoints']
                bs_wrist = bs_kpts.get(wrist_key, {})
                if bs_wrist.get('visible') and bs_wrist.get('x') is not None:
                    bs_cx = _bs_body_cx(bs_kpts)
                    if bs_cx is not None:
                        backswing_wrist_offset = bs_wrist['x'] - bs_cx

            # 結合球追蹤：判斷是擊到球還是空揮
            ball_confirmed = False
            ball_dist = None
            if wrist.get('x') is not None:
                ball_pos = nearest_ball(curr['frame'])
                if ball_pos is not None:
                    ball_dist = math.hypot(ball_pos[0] - wrist['x'], ball_pos[1] - wrist['y'])
                    if ball_dist <= ball_hit_distance:
                        ball_confirmed = True

            if ball_confirmed:
                confirmed_count += 1
            else:
                air_swing_count += 1

            shot_body_cx = _body_cx_from_kpts(kpts)
            shot_court_dev = (
                (shot_body_cx - body_cx_median) / body_cx_std
                if shot_body_cx is not None and body_cx_median is not None and body_cx_std > 5
                else None
            )

            # 手腕在最高速幀的水平移動方向（後/前視角可用於判斷揮拍方向）
            wrist_dx = None
            if peak_idx > 0:
                prev_w = wrist_vels[peak_idx - 1]['pose_data']['pose']['keypoints'].get(wrist_key, {})
                curr_w = kpts.get(wrist_key, {})
                if prev_w.get('visible') and curr_w.get('visible'):
                    wrist_dx = curr_w['x'] - prev_w['x']

            # 衝擊幀手腕偏移量（相對於身體中心）：在衝擊當下，正手/反手揮拍方向不同
            impact_wrist_offset = None
            impact_wrist = kpts.get(wrist_key, {})
            if impact_wrist.get('visible') and impact_wrist.get('x') is not None and shot_body_cx is not None:
                impact_wrist_offset = impact_wrist['x'] - shot_body_cx

            # 非慣用手（左手）在衝擊幀的偏移量：雙手反手時左手腕偏右
            other_wrist_key2 = 'left_wrist' if dominant_hand == 'right' else 'right_wrist'
            other_impact_wrist = kpts.get(other_wrist_key2, {})
            left_impact_offset = None
            if other_impact_wrist.get('visible') and other_impact_wrist.get('x') is not None and shot_body_cx is not None:
                left_impact_offset = other_impact_wrist['x'] - shot_body_cx

            shot_type = self._classify_by_ball_position(
                curr['frame'], kpts, ball_pos_map, dominant_hand,
                backswing_wrist_offset=backswing_wrist_offset,
                body_rotation=analysis.get('body_rotation'),
                ball_confirmed=ball_confirmed,
                court_body_cx=shot_body_cx,
                body_cx_median=body_cx_median,
                body_cx_std=body_cx_std,
                wrist_dx=wrist_dx,
                impact_wrist_offset=impact_wrist_offset,
                left_impact_offset=left_impact_offset,
            )

            # 信心：以「超過閾值的幅度」正規化速度，再視是否擊中球加分。
            # 分母用 threshold * 3：速度達 3 倍閾值時視為滿分（0 → 1 的平滑梯度）。
            # 絕大多數影片球追蹤精度不足（ball_confirmed 幾乎都是 False），
            # 所以空揮不應大幅降分，改用 0.85 作為基準乘數。
            vel_score = min(curr['velocity'] / (threshold * 3.0), 1.0)
            if ball_confirmed:
                dist_score = max(0.0, 1.0 - (ball_dist or 0) / ball_hit_distance)
                conf = float(vel_score * (0.7 + 0.3 * dist_score))
            else:
                conf = float(vel_score * 0.85)  # 空揮：速度仍是主要信心來源

            shots.append({
                'frame': curr['frame'],
                'timestamp': curr['frame'] / fps,
                'type': shot_type,
                'side': dominant_hand if shot_type == 'forehand' else ('left' if dominant_hand == 'right' else 'right'),
                'confidence': conf,
                'ball_contact_frame': curr['frame'],
                'swing_velocity': curr['velocity'],
                'ball_distance': ball_dist,
                'ball_confirmed': ball_confirmed,   # True=擊到球, False=空揮
                '_has_body': shot_body_cx is not None,  # 該幀是否偵測到球員軀幹
                '_court_dev': shot_court_dev,
                'direction': (0, 0),
                'ball_position': ball_pos_map.get(curr['frame'], (0, 0)),
                'pose_analysis': {
                    'body_rotation': analysis.get('body_rotation', 0),
                    'arm_extension': analysis.get('arm_extension', 0),
                    'wrist_height': analysis.get('wrist_height', 0),
                    'balance_score': analysis.get('balance_score', 0),
                    'swing_angle': analysis.get('swing_angle', 0),
                },
                'pose_score': self.calculate_pose_score(analysis),
            })

        # Spike recovery: for any segment-peak that is a tracking spike (no body, vel > 60),
        # inject the best nearby has-body wrist_vel frame as an additional candidate.
        # filter_duplicate_shots will then pick the has-body one via _eff_vel comparison.
        _mgr = max(20, int(1.5 * fps) + 1)
        _existing_frames = {s['frame'] for s in shots}
        _wv_idx = {wv['frame']: i for i, wv in enumerate(wrist_vels)}
        _recovery = []
        for _shot in shots:
            if _shot.get('_has_body', True) or _shot.get('swing_velocity', 0) <= 60:
                continue
            _best_wv, _best_vel = None, 6.0
            for _wv in wrist_vels:
                _f = _wv['frame']
                if abs(_f - _shot['frame']) >= _mgr or _f in _existing_frames:
                    continue
                if _body_cx_from_kpts(_wv['pose_data']['pose']['keypoints']) is not None and _wv['velocity'] > _best_vel:
                    _best_vel = _wv['velocity']
                    _best_wv = _wv
            if _best_wv is None:
                continue
            _kpts_r = _best_wv['pose_data']['pose']['keypoints']
            _a_r = _best_wv['pose_data']['analysis']
            _cx_r = _body_cx_from_kpts(_kpts_r)
            _w_r = _kpts_r.get(wrist_key, {})
            _iwo_r = (_w_r['x'] - _cx_r) if _w_r.get('visible') and _cx_r is not None else None
            _ow_r = _kpts_r.get('left_wrist' if dominant_hand == 'right' else 'right_wrist', {})
            _liwo_r = (_ow_r['x'] - _cx_r) if _ow_r.get('visible') and _cx_r is not None else None
            _ri = _wv_idx.get(_best_wv['frame'])
            _wdx_r = None
            if _ri is not None and _ri > 0:
                _pw_r = wrist_vels[_ri - 1]['pose_data']['pose']['keypoints'].get(wrist_key, {})
                _cw_r = _kpts_r.get(wrist_key, {})
                if _pw_r.get('visible') and _cw_r.get('visible'):
                    _wdx_r = _cw_r['x'] - _pw_r['x']
            _type_r = self._classify_by_ball_position(
                _best_wv['frame'], _kpts_r, ball_pos_map, dominant_hand,
                backswing_wrist_offset=None,
                body_rotation=_a_r.get('body_rotation'),
                ball_confirmed=False,
                court_body_cx=_cx_r,
                body_cx_median=body_cx_median,
                body_cx_std=body_cx_std,
                wrist_dx=_wdx_r,
                impact_wrist_offset=_iwo_r,
                left_impact_offset=_liwo_r,
            )
            _recovery.append({
                'frame': _best_wv['frame'],
                'timestamp': _best_wv['frame'] / fps,
                'type': _type_r,
                'side': dominant_hand if _type_r == 'forehand' else ('left' if dominant_hand == 'right' else 'right'),
                'confidence': min(_best_wv['velocity'] / 50.0, 1.0) * 0.7,
                'ball_contact_frame': _best_wv['frame'],
                'swing_velocity': _best_wv['velocity'],
                'ball_distance': None,
                'ball_confirmed': False,
                '_has_body': True,
                '_court_dev': ((_cx_r - body_cx_median) / body_cx_std if _cx_r is not None and body_cx_median is not None and body_cx_std > 5 else None),
                'direction': (0, 0),
                'ball_position': ball_pos_map.get(_best_wv['frame'], (0, 0)),
                'pose_analysis': {k: _a_r.get(k, 0) for k in ['body_rotation', 'arm_extension', 'wrist_height', 'balance_score', 'swing_angle']},
                'pose_score': self.calculate_pose_score(_a_r),
            })
            _existing_frames.add(_best_wv['frame'])
            print(f"[SpikeRecover] spike@{_shot['frame']}(vel={_shot['swing_velocity']:.0f}) → inject {_best_wv['frame']}(vel={_best_wv['velocity']:.1f}) as {_type_r}")
        shots.extend(_recovery)

        med_str = f"{body_cx_median:.0f}" if body_cx_median is not None else "N/A"
        print(f"[PoseShot] 揮拍={len(shots)} (擊到球={confirmed_count}, 空揮={air_swing_count}, "
              f"閾值={threshold:.1f}px/frame[{threshold_source}], fps={fps:.0f}, "
              f"cx_median={med_str} cx_std={body_cx_std:.0f})")
        return self.filter_duplicate_shots(shots, fps=fps)

    def _detect_camera_side(self, pose_data_all):
        """
        用左右肩/髖在螢幕上的 x 排序判斷視角，這比鼻子-耳朵更直接也更穩。

        原理：COCO 關鍵點的 left/right 是依球員身體解剖學標的。
          - right_shoulder.x > left_shoulder.x → 後視角（背對鏡頭，無鏡像）
            → 球員右側 = 螢幕右側
          - right_shoulder.x < left_shoulder.x → 前視角（面對鏡頭，鏡像）
            → 球員右側 = 螢幕左側
          - 差異不顯著（純側面）→ 'side'，分類 fallback 到其他訊號

        回傳 'back' / 'front' / 'side' / None；同時把 player_facing 設為 None。
        """
        diffs = []  # right_keypoint.x - left_keypoint.x；正值=後視角
        for pd in pose_data_all:
            kpts = pd['pose']['keypoints']
            for lk, rk in [('left_shoulder', 'right_shoulder'), ('left_hip', 'right_hip')]:
                lp, rp = kpts.get(lk, {}), kpts.get(rk, {})
                if lp.get('visible') and rp.get('visible'):
                    diffs.append(rp['x'] - lp['x'])

        self.player_facing = None

        if len(diffs) < 5:
            print(f"[CameraDetect] 樣本不足 ({len(diffs)})，視角未知")
            return None

        avg = float(np.mean(diffs))
        if avg > 30:
            print(f"[CameraDetect] shoulder/hip x-diff avg={avg:+.1f}px → back (後視角)")
            return 'back'
        if avg < -30:
            print(f"[CameraDetect] shoulder/hip x-diff avg={avg:+.1f}px → front (前視角，鏡像)")
            return 'front'

        # Side view: detect player_facing from nose relative to shoulder midpoint.
        # In a side view, the nose sticks out in the direction the player faces.
        nose_diffs = []
        for pd in pose_data_all:
            kpts = pd['pose']['keypoints']
            nose = kpts.get('nose', {})
            ls = kpts.get('left_shoulder', {})
            rs = kpts.get('right_shoulder', {})
            if nose.get('visible') and ls.get('visible') and rs.get('visible'):
                mid_x = (ls['x'] + rs['x']) / 2
                nose_diffs.append(nose['x'] - mid_x)
        if nose_diffs:
            avg_nose = float(np.mean(nose_diffs))
            if avg_nose > 15:
                self.player_facing = 'facing_right'
            elif avg_nose < -15:
                self.player_facing = 'facing_left'
        print(f"[CameraDetect] shoulder/hip x-diff avg={avg:+.1f}px → side  player_facing={self.player_facing}")
        return 'side'

    def _side_to_fhbh(self, ref_left_of_body, dominant_hand):
        """
        把「參考點 (球 / 手腕) 是否在身體中心線左側」轉成正反手。

        關鍵：先判定「螢幕的哪一側對應球員的『右側 (dominant for right-handed)』」，
        再決定參考點是否在球員右側 → 正反手。

        camera_side 取值：
          'back'  : 後視角，球員右側 = 螢幕右側 → ref_left=True 表示在球員左側
          'front' : 前視角(鏡像)，球員右側 = 螢幕左側 → ref_left=True 表示在球員右側
          'side' / None : 視角不明，用 'back' 當預設（最常見的後方架機）
        """
        cam = self.camera_side
        if cam == 'front':
            ref_on_player_right = ref_left_of_body
        else:
            # 'back' / 'side' / None 都當後視角處理
            ref_on_player_right = not ref_left_of_body

        if dominant_hand == 'right':
            return 'forehand' if ref_on_player_right else 'backhand'
        return 'forehand' if not ref_on_player_right else 'backhand'

    def _classify_by_ball_position(self, frame, kpts, ball_pos_map, dominant_hand,
                                   backswing_wrist_offset=None, body_rotation=None,
                                   ball_confirmed=False,
                                   court_body_cx=None, body_cx_median=None, body_cx_std=1.0,
                                   wrist_dx=None,
                                   impact_wrist_offset=None, left_impact_offset=None):
        """
        多信號正反手分類。

        Side view（camera_side=='side'）：
          1. 球場位置（court_body_cx vs median）→ 最可靠的側面訊號
          2. body_rotation → 次要
          3. 預設 forehand

        Back/front view（'back'/'front'/None）：
          1. 強 backswing 手腕偏移（|offset| > 15px）→ 幾何最直接
          2. 球場位置（|deviation| > 0.5 std）→ 球員位置相對中心
          3. 球 x（ball_confirmed=True）→ 球在身體哪側
          4. body_rotation → 肩線扭轉
          5. 預設 forehand
        """
        camera = self.camera_side
        facing = self.player_facing

        body_center_x = None
        for lk, rk in [('left_hip', 'right_hip'), ('left_shoulder', 'right_shoulder')]:
            if kpts.get(lk, {}).get('visible') and kpts.get(rk, {}).get('visible'):
                body_center_x = (kpts[lk]['x'] + kpts[rk]['x']) / 2
                break

        # ── 球場位置訊號（court position） ──────────────────────────────
        # 側面視角用較寬鬆的閾值（0.15σ）：因為 bs_offset 被跳過，此為主要信號
        # 後/前視角用較保守的閾值（0.4σ）：有 bs_offset 作為主要信號
        court_cls = None
        court_deviation = None
        if (court_body_cx is not None and body_cx_median is not None
                and body_cx_std is not None and body_cx_std > 5):
            court_deviation = (court_body_cx - body_cx_median) / body_cx_std
            court_threshold = 0.12 if camera == 'side' else 0.15
            if abs(court_deviation) > court_threshold:
                is_left = court_body_cx < body_cx_median
                court_cls = self._side_to_fhbh(is_left, dominant_hand)

        # ── 側面視角 ─────────────────────────────────────────────────
        if camera == 'side':
            dev_str  = f"{court_deviation:.2f}" if court_deviation is not None else "N/A"
            bs_str   = f"{backswing_wrist_offset:+.0f}" if backswing_wrist_offset is not None else "N/A"
            imp_str  = f"{impact_wrist_offset:+.0f}" if impact_wrist_offset is not None else "N/A"
            limp_str = f"{left_impact_offset:+.0f}" if left_impact_offset is not None else "N/A"
            wdx_str  = f"{wrist_dx:+.0f}" if wrist_dx is not None else "N/A"
            print(f"[Classify] frame={frame} DIAG(side): "
                  f"bs={bs_str} impact={imp_str} left={limp_str} wdx={wdx_str} court_dev={dev_str} facing={facing}")

            # 前進方向符號：facing_right 時球員往右揮 → 正手手腕偏右(+)，facing_left 時反之
            fwd = -1 if facing == 'facing_left' else 1

            # 規則 1：慣用手腕強烈偏向前進方向(>50px)且非慣用手腕也往同側(>40px)
            # → 雙臂同側 = 慣用臂主導 = 正手（閾值較嚴以免誤觸反手揮拍）
            # 例外：球場位置明顯偏反手側（dev < -0.7σ）時不信任此規則，
            #       因為球員奔跑時手腕偏移可能與擊球方向無關
            court_says_bh = (court_deviation is not None and court_deviation * fwd < -0.7)
            if (not court_says_bh and
                    impact_wrist_offset is not None and impact_wrist_offset * fwd > 50 and
                    left_impact_offset is not None and left_impact_offset * fwd > 40):
                print(f"[Classify] frame={frame} src=wrist_fh(side) "
                      f"dom={impact_wrist_offset:+.0f} ndom={left_impact_offset:+.0f} → forehand")
                return 'forehand'

            # 規則 2：慣用手腕接近身體中心（< 15px 或不可見）且非慣用手腕強力偏向另一側
            # → 雙手反手特徵：慣用手腕靜止在握把，非慣用臂延伸向前
            dom_near_center = (impact_wrist_offset is None or abs(impact_wrist_offset) < 15)
            if dom_near_center and left_impact_offset is not None and left_impact_offset * fwd < -42:
                print(f"[Classify] frame={frame} src=wrist_bh(side) "
                      f"dom={imp_str} ndom={left_impact_offset:+.0f} → backhand")
                return 'backhand'

            # 規則 3：球場位置（身體中心相對中位數）
            if court_cls is not None:
                print(f"[Classify] frame={frame} src=court(side) "
                      f"cx={court_body_cx:.0f} med={body_cx_median:.0f} dev={court_deviation:.2f} → {court_cls}")
                return court_cls

            print(f"[Classify] frame={frame} src=default(side) → forehand")
            return 'forehand'

        # ── 後/前視角 ────────────────────────────────────────────────
        # 診斷：顯示所有可用信號
        _bs  = f"{backswing_wrist_offset:+.0f}" if backswing_wrist_offset is not None else "N/A"
        _imp = f"{impact_wrist_offset:+.0f}"    if impact_wrist_offset  is not None else "N/A"
        _dev = f"{court_deviation:.2f}"         if court_deviation       is not None else "N/A"
        _cx  = f"{court_body_cx:.0f}"           if court_body_cx         is not None else "N/A"
        print(f"[Classify] frame={frame} DIAG(back): "
              f"bs={_bs} impact={_imp} court_dev={_dev} cx={_cx} camera={camera}")

        # 1. 球場位置（最可靠）—— 正 bs_offset 對不同球員、不同揮拍方式都可能出現，
        #    不能作為正手的可靠指標；而球員橫向移動位置往往與正/反手高度相關。
        if court_cls is not None:
            print(f"[Classify] frame={frame} src=court "
                  f"cx={_cx} med={body_cx_median:.0f} dev={_dev} → {court_cls}")
            return court_cls

        # 2. 明確的引拍反手信號：手腕在身體左側（負值偏移 < -15px）
        #    正值偏移不採用，因為正手和反手引拍都可能使慣用手腕偏右。
        if backswing_wrist_offset is not None and backswing_wrist_offset < -15:
            cls = self._side_to_fhbh(True, dominant_hand)
            print(f"[Classify] frame={frame} src=bs_neg "
                  f"bs={_bs} camera={camera} → {cls}")
            return cls

        # 3. 手腕水平速度方向（後視角：向右 = 反手；前視角透過 _side_to_fhbh 修正）
        if wrist_dx is not None and abs(wrist_dx) > 10:
            is_left = (wrist_dx > 0)
            cls = self._side_to_fhbh(is_left, dominant_hand)
            print(f"[Classify] frame={frame} src=wrist_dx dx={wrist_dx:+.1f} → {cls}")
            return cls

        # 4. 球位置（已確認擊球）
        if ball_confirmed and body_center_x is not None:
            for offset in range(-5, 6):
                pos = ball_pos_map.get(frame + offset)
                if pos is not None:
                    is_left = pos[0] < body_center_x
                    cls = self._side_to_fhbh(is_left, dominant_hand)
                    print(f"[Classify] frame={frame} src=ball "
                          f"ball_x={pos[0]:.0f} body_cx={body_center_x:.0f} → {cls}")
                    return cls

        # 5. body_rotation
        if body_rotation is not None and abs(body_rotation) > 5:
            is_fh = (body_rotation > 0) if dominant_hand == 'right' else (body_rotation < 0)
            cls = 'forehand' if is_fh else 'backhand'
            print(f"[Classify] frame={frame} src=rotation rot={body_rotation:.1f} → {cls}")
            return cls

        print(f"[Classify] frame={frame} src=default bs={_bs} dev={_dev} → forehand")
        return 'forehand'

    def _merge_shots(self, primary_shots, secondary_shots, min_gap_frames=20):
        """
        合併球軌跡偵測和姿態偵測的揮拍結果。
        primary_shots 優先保留；secondary_shots 中距離 primary 任一擊球
        超過 min_gap_frames 幀的才補入（避免重複）。
        """
        if not secondary_shots:
            return primary_shots

        primary_frames = {s['frame'] for s in primary_shots}
        merged = list(primary_shots)

        for ps in secondary_shots:
            too_close = any(abs(ps['frame'] - pf) < min_gap_frames for pf in primary_frames)
            if not too_close:
                merged.append(ps)
                primary_frames.add(ps['frame'])

        merged.sort(key=lambda s: s['frame'])
        print(f"[Merge] ball={len(primary_shots)} pose={len(secondary_shots)} → merged={len(merged)}")
        return merged

    def filter_duplicate_shots(self, shots, fps=30):
        """
        過濾重複擊球的安全網。連續段 segmentation 已處理單段內的多峰，
        這裡用 1.5 秒間隔處理「同一揮拍中速度短暫掉到閾值下、又回升」的情況
        （引拍 → 速度回落 → 擊球加速，會被切成兩段需要 merge）。
        """
        if not shots:
            return shots

        min_gap = max(20, int(1.5 * fps) + 1)
        # Extended window: same-type shots where one has a court/ball signal and the
        # other doesn't are treated as duplicates even if gap < 1.7×fps.
        ext_gap = int(1.7 * fps) + 1
        filtered = []
        shots.sort(key=lambda x: x['frame'])

        def _eff_vel(s):
            """有軀幹偵測→用真實速度；無軀幹（追蹤失誤）→速度視為 0，優先讓出位置。"""
            return s.get('swing_velocity', 0) if s.get('_has_body', True) else 0.0

        def _has_signal(s):
            """Has a meaningful court-position or ball-contact signal."""
            if s.get('ball_confirmed'):
                return True
            dev = s.get('_court_dev')
            return dev is not None and abs(dev) > 0.12

        for shot in shots:
            replaced = False
            for idx, existing in enumerate(filtered):
                gap = abs(shot['frame'] - existing['frame'])
                if gap < min_gap:
                    if _eff_vel(shot) > _eff_vel(existing):
                        filtered[idx] = shot
                    replaced = True
                    break
                # Same-type extended dedup: drop the signal-less shot when a
                # signal-bearing shot of the same type is within 1.7×fps.
                if (gap < ext_gap
                        and shot.get('type') == existing.get('type')
                        and _has_signal(existing) and not _has_signal(shot)):
                    replaced = True
                    break
                if (gap < ext_gap
                        and shot.get('type') == existing.get('type')
                        and _has_signal(shot) and not _has_signal(existing)):
                    filtered[idx] = shot
                    replaced = True
                    break
            if not replaced:
                filtered.append(shot)

        # Prune a spurious pre-rally first shot: if we still have ≥5 shots and
        # the first shot has no ball confirmation AND its gap to shot 2 is
        # noticeably smaller than the median inter-shot gap for the rest,
        # treat it as a warm-up swing and remove it.
        if len(filtered) >= 5:
            inner_gaps = [filtered[i+1]['frame'] - filtered[i]['frame']
                          for i in range(1, len(filtered) - 1)]
            if inner_gaps:
                med_gap = sorted(inner_gaps)[len(inner_gaps) // 2]
                first_gap = filtered[1]['frame'] - filtered[0]['frame']
                if not filtered[0].get('ball_confirmed') and first_gap < 0.70 * med_gap:
                    print(f"[PruneFirst] remove warm-up@{filtered[0]['frame']} "
                          f"first_gap={first_gap} < 0.70×med={med_gap:.0f}")
                    filtered = filtered[1:]

        return filtered

    def calculate_hit_metrics(self, shots, tracking_results, frame_height, pose_data_all=None):
        """計算擊球指標"""
        hit_y_coords = []
        hit_angles = []
        wrist_heights = []

        ball_positions = {
            f['frame_number']: f['detections'][0]['center']
            for f in tracking_results.get('ball_positions', [])
            if f.get('detections')
        }

        for shot in shots:
            frame_num = shot.get('ball_contact_frame')

            # 從球位置計算
            if frame_num in ball_positions and frame_height > 0:
                y_coord = ball_positions[frame_num][1]
                hit_y_coords.append(y_coord)

                if 'direction' in shot and shot['direction'][0] != 0:
                    dx, dy = shot['direction']
                    angle_deg = math.degrees(math.atan2(-dy, dx))
                    hit_angles.append(angle_deg)

            # 從姿態數據計算手腕高度
            if shot.get('pose_analysis'):
                wrist_h = shot['pose_analysis'].get('wrist_height', 0)
                if wrist_h > 0:
                    wrist_heights.append(wrist_h)

        # 計算平均高度
        if wrist_heights:
            # 優先使用姿態數據的手腕高度
            hit_height_m = round(np.mean(wrist_heights) * 1.5, 2)  # 轉換為約略公尺
        elif hit_y_coords and frame_height > 0:
            avg_y = np.mean(hit_y_coords)
            hit_height_m = round(1.5 * (frame_height - avg_y) / frame_height, 2)
        else:
            hit_height_m = 0.0

        # 計算平均角度
        if hit_angles:
            avg_angle_deg = round(np.mean(hit_angles), 2)
        else:
            avg_angle_deg = 0.0

        return {
            'average_hit_height': hit_height_m,
            'average_hit_angle': avg_angle_deg
        }
