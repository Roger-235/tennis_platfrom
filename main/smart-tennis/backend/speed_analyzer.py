import numpy as np
import cv2
from scipy.signal import savgol_filter
from scipy.spatial.distance import euclidean
import math

class SpeedAnalyzer:
    def __init__(self):
        """
        初始化速度分析器
        """
        # 標準網球場尺寸 (米)
        self.court_length = 23.77  # 78 feet
        self.court_width = 10.97   # 36 feet for doubles
        
        # 像素到真實世界的轉換比例 (需要標定)
        self.pixel_to_meter_ratio = None

        # 球場顏色偵測到的水平覆蓋率（用於 fallback 估算）
        self._estimated_court_coverage = 0.7  # 預設 70%（比原本 80% 保守）
        
        # 平滑參數（窗口越大，單幀跳幀影響越小；需為奇數）
        self.smoothing_window = 9
        self.polynomial_order = 2
        
        # 初速度計算參數: 取軌跡前 N 幀的速度來計算初速
        # 為了更靈敏地捕捉瞬時速度，這裡的 N 值不宜過大
        self.initial_speed_frames = 3 
        
    def analyze_speed(self, tracking_results):
        """
        分析網球速度，並計算初速度。
        """
        print("開始分析網球速度...")
        
        if not tracking_results or not tracking_results.get('trajectories'):
            return {
                'max_speed': 0.0,
                'avg_speed': 0.0,
                'max_initial_speed_kmh': 0.0,
                'avg_initial_speed_kmh': 0.0,
                'speed_distribution': [],
                'trajectory_speeds': []
            }
        
        fps = tracking_results['video_info']['fps']
        
        trajectory_speeds = []
        all_speeds = []
        all_initial_speeds_pixel = [] # 用於收集所有軌跡的初速度 (像素/秒)
        
        for trajectory in tracking_results['trajectories']:
            if trajectory and len(trajectory['positions']) > 2:
                
                # 1. 計算平滑後的軌跡速度 (用於 avg_speed 和 max_speed)
                speeds = self.calculate_trajectory_speed(trajectory, fps)
                
                # 2. 【修正後的初速度計算】：使用原始數據的前 N 幀速度
                raw_initial_speeds = self.calculate_raw_speed_segment(
                    trajectory, 
                    start_index=0, 
                    # 計算 N 幀的速度，需要 N+1 個位置 (長度為 N+1)
                    end_index=self.initial_speed_frames + 1, 
                    fps=fps
                )
                
                # *** 關鍵修改：取原始速度區間的最大值，作為該軌跡的初速度 ***
                initial_speed_pixel = max(raw_initial_speeds) if raw_initial_speeds else 0.0
                all_initial_speeds_pixel.append(initial_speed_pixel)
                
                
                trajectory_speeds.append({
                    'trajectory_id': trajectory['id'],
                    'speeds': speeds,
                    'max_speed': max(speeds) if speeds else 0.0,
                    'avg_speed': np.mean(speeds) if speeds else 0.0,
                    'initial_speed_pixel': initial_speed_pixel # 新增：像素初速度
                })
                all_speeds.extend(speeds)
        
        # 統計分析
        max_speed = max(all_speeds) if all_speeds else 0.0
        avg_speed = np.mean(all_speeds) if all_speeds else 0.0
        
        # 速度分布
        speed_distribution = self.create_speed_distribution(all_speeds)
        
        # 估算真實世界速度 (包含所有速度和初速度)
        estimated_real_speeds = self.estimate_real_world_speeds(all_speeds, all_initial_speeds_pixel, tracking_results)

        # 速度分布使用過濾後的 km/h 速度（才有意義）
        kmh_distribution_speeds = estimated_real_speeds.get('_filtered_kmh_for_dist', [])
        speed_distribution = self.create_speed_distribution(kmh_distribution_speeds)

        return {
            'max_speed': max_speed,
            'avg_speed': avg_speed,
            'max_speed_kmh': estimated_real_speeds['max_speed_kmh'],
            'avg_speed_kmh': estimated_real_speeds['avg_speed_kmh'],
            'max_initial_speed_kmh': estimated_real_speeds['max_initial_speed_kmh'],
            'avg_initial_speed_kmh': estimated_real_speeds['avg_initial_speed_kmh'],
            # 頂層欄位（前端直接讀取）
            'calibration_method': estimated_real_speeds.get('calibration_method', 'estimated'),
            'calibration_required': estimated_real_speeds.get('calibration_required', False),
            'speed_distribution': speed_distribution,
            'trajectory_speeds': trajectory_speeds,
            'pixel_speeds': all_speeds,
            'calibration_info': {
                'pixel_to_meter_ratio': self.pixel_to_meter_ratio,
                'calibration_method': estimated_real_speeds.get('calibration_method', 'estimated')
            }
        }
        
    def calculate_raw_speed_segment(self, trajectory, start_index, end_index, fps):
        """
        計算軌跡中特定區間的原始 (未平滑) 像素速度。
        """
        positions = trajectory['positions']
        speeds = []
        
        # 確保索引有效
        if len(positions) <= start_index:
            return []
        if len(positions) < end_index:
            end_index = len(positions)
            
        # 迭代計算區間內的速度
        for i in range(start_index + 1, end_index):
            prev_pos = positions[i-1]
            curr_pos = positions[i]
            
            dx = curr_pos[0] - prev_pos[0]
            dy = curr_pos[1] - prev_pos[1]
            distance = math.sqrt(dx**2 + dy**2)
            
            dt = 1.0 / fps
            # 確保速度不為 NaN 或 Inf，並將其限制為非負數
            speed = distance / dt if dt > 0 else 0.0
            speeds.append(speed)
            
        return speeds

    def calculate_trajectory_speed(self, trajectory, fps):
        """
        計算單條軌跡的速度 (使用平滑後的數據)
        """
        positions = trajectory['positions']
        if len(positions) < 2:
            return []
        
        # 平滑軌跡
        smoothed_positions = self.smooth_trajectory(positions)
        
        speeds = []
        for i in range(1, len(smoothed_positions)):
            # 計算位移
            dx = smoothed_positions[i][0] - smoothed_positions[i-1][0]
            dy = smoothed_positions[i][1] - smoothed_positions[i-1][1]
            distance = math.sqrt(dx**2 + dy**2)
            
            # 計算時間差
            dt = 1.0 / fps
            
            # 計算速度 (像素/秒)
            speed = distance / dt if dt > 0 else 0.0
            speeds.append(speed)
        
        return speeds
    
    def smooth_trajectory(self, positions):
        """
        平滑軌跡數據
        """
        if len(positions) < self.smoothing_window:
            return positions
        
        # 確保窗口大小是奇數
        window_length = self.smoothing_window
        if window_length % 2 == 0:
            window_length += 1
            
        if len(positions) < window_length:
            return positions
            
        x_coords = [pos[0] for pos in positions]
        y_coords = [pos[1] for pos in positions]
        
        try:
            # 使用 Savitzky-Golay 濾波器平滑
            smoothed_x = savgol_filter(x_coords, window_length, self.polynomial_order)
            smoothed_y = savgol_filter(y_coords, window_length, self.polynomial_order)

            return list(zip(smoothed_x, smoothed_y))
        except Exception:
            # 如果平滑失敗，返回原始數據
            return positions
    
    def estimate_real_world_speeds(self, pixel_speeds, pixel_initial_speeds, tracking_results):
        """
        估算真實世界速度
        """
        if not pixel_speeds:
            return {
                'max_speed_kmh': 0.0, 'avg_speed_kmh': 0.0, 
                'max_initial_speed_kmh': 0.0, 'avg_initial_speed_kmh': 0.0,
                'calibration_method': 'none'
            }
        
        # --- 確定轉換比例（優先序：已標定 > 球直徑 > 80% 估算）---
        if self.pixel_to_meter_ratio:
            estimated_pixel_to_meter = self.pixel_to_meter_ratio
            method = 'calibrated'
        elif self._calibrate_from_ball_size(tracking_results):
            estimated_pixel_to_meter = self.pixel_to_meter_ratio
            method = 'ball_diameter'
        else:
            video_info = tracking_results.get('video_info', {})
            width = video_info.get('width', 1920)
            # 使用球場顏色偵測到的覆蓋率（auto_calibrate_from_video 已計算）
            # 偵測失敗時預設 0.70（比原本 0.80 保守，減少高速誤報）
            coverage = self._estimated_court_coverage
            estimated_court_width_pixels = width * coverage
            estimated_pixel_to_meter = self.court_width / estimated_court_width_pixels
            method = 'estimated'
        
        # --- 轉換所有速度 ---
        
        # 1. 軌跡速度
        meter_speeds = [speed * estimated_pixel_to_meter for speed in pixel_speeds]
        kmh_speeds = [speed * 3.6 for speed in meter_speeds]  # m/s to km/h
        
        # 2. 初速度
        meter_initial_speeds = [speed * estimated_pixel_to_meter for speed in pixel_initial_speeds]
        kmh_initial_speeds = [speed * 3.6 for speed in meter_initial_speeds]

        
        # --- 過濾離群值 ---
        # 步驟 1：只保留「球在飛行中」的速度（>15 km/h），排除靜止 / 追蹤間隙
        in_motion = [s for s in kmh_speeds if 15 <= s <= 220]

        # 步驟 2：IQR 過濾（只在有足夠樣本時）
        # 使用 1.5 倍 IQR（標準 Tukey fence），排除跳幀產生的假高速
        if len(in_motion) >= 6:
            q1 = float(np.percentile(in_motion, 25))
            q3 = float(np.percentile(in_motion, 75))
            iqr = q3 - q1
            upper = q3 + 1.5 * iqr
            upper = min(upper, 220)  # 業餘網球不超過 220 km/h
            filtered_kmh_speeds = [s for s in in_motion if s <= upper]
        else:
            filtered_kmh_speeds = in_motion

        if not filtered_kmh_speeds and pixel_speeds:
            # 全部被過濾掉 → 使用縮放後備
            scale_factor = 60 / max(pixel_speeds) if max(pixel_speeds) > 0 else 1.0
            kmh_speeds = [s * scale_factor for s in pixel_speeds]
            kmh_initial_speeds = [s * scale_factor for s in pixel_initial_speeds]
            filtered_kmh_speeds = [s for s in kmh_speeds if 15 <= s <= 220]
            method = 'scaled_fallback'

        
        # --- 返回結果 ---
        max_initial_speed = max(kmh_initial_speeds) if kmh_initial_speeds else 0.0
        avg_initial_speed = float(np.mean(kmh_initial_speeds)) if kmh_initial_speeds else 0.0

        # 若初速度極小，如實回傳 0.0 並標記 calibration_required，
        # 不強制填入假數值。
        calibration_required = avg_initial_speed < 1.0 and max_initial_speed < 1.0

        return {
            'max_speed_kmh': round(max(filtered_kmh_speeds), 2) if filtered_kmh_speeds else 0.0,
            'avg_speed_kmh': round(np.mean(filtered_kmh_speeds), 2) if filtered_kmh_speeds else 0.0,
            'max_initial_speed_kmh': round(max_initial_speed, 2),
            'avg_initial_speed_kmh': round(avg_initial_speed, 2),
            'calibration_method': method,
            'calibration_required': calibration_required,
            '_filtered_kmh_for_dist': filtered_kmh_speeds,  # 供 speed_distribution 使用
        }
    
    def create_speed_distribution(self, speeds):
        """
        創建速度分布統計
        """
        if not speeds:
            return []
        
        # 創建速度區間 (程式碼保持不變)
        min_speed = min(speeds)
        max_speed = max(speeds)
        
        if max_speed == min_speed:
            return [{'range': f'{min_speed:.1f}', 'count': len(speeds)}]
        
        num_bins = min(10, len(set(speeds)))  # 最多10個區間
        bin_width = (max_speed - min_speed) / num_bins
        
        distribution = []
        for i in range(num_bins):
            bin_start = min_speed + i * bin_width
            bin_end = bin_start + bin_width
            
            count = sum(1 for speed in speeds if bin_start <= speed < bin_end)
            if i == num_bins - 1:  # 最後一個區間包含最大值
                count = sum(1 for speed in speeds if bin_start <= speed <= bin_end)
            
            distribution.append({
                'range': f'{bin_start:.1f}-{bin_end:.1f}',
                'count': count,
                'percentage': (count / len(speeds)) * 100
            })
        
        return distribution
    
    def auto_calibrate_from_video(self, video_path: str) -> bool:
        """
        從影片自動偵測球場線並校正 pixel_to_meter_ratio。
        成功回傳 True，失敗回傳 False（繼續使用估算值）。
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return False

        # 從前 60 幀中挑選最亮（最清楚）的一幀
        best_frame = None
        best_brightness = -1
        total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 60)

        for _ in range(total):
            ret, frame = cap.read()
            if not ret:
                break
            brightness = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()
            if brightness > best_brightness:
                best_brightness = brightness
                best_frame = frame.copy()

        cap.release()

        if best_frame is None:
            return False

        # 方法 A：球場角落偵測（俯角效果最好）
        corners = self._detect_court_corners(best_frame)
        if corners is not None:
            success = self.calibrate_with_court_markers(best_frame, corners)
            if success:
                print(f'[AutoCalib] 球場線校正成功，pixel_to_meter={self.pixel_to_meter_ratio:.6f}')
                return True

        # 方法 A2：近側底線長度（底線後方鏡頭最可靠）
        if self._calibrate_from_nearest_baseline(best_frame):
            print(f'[AutoCalib] 底線標定成功，pixel_to_meter={self.pixel_to_meter_ratio:.6f}')
            return True

        # 方法 B：球網高度偵測（側拍效果最好）
        net_ratio = self._detect_net_height(best_frame)
        if net_ratio is not None:
            self.pixel_to_meter_ratio = net_ratio
            print(f'[AutoCalib] 球網高度校正成功，pixel_to_meter={self.pixel_to_meter_ratio:.6f}')
            return True

        # A/B 都失敗：用顏色偵測估算球場覆蓋率，改善 fallback
        coverage = self._estimate_court_coverage(best_frame)
        self._estimated_court_coverage = coverage
        print(f'[AutoCalib] 自動校正失敗，球場顏色估算覆蓋率={coverage:.0%}')
        return False

    def _detect_net_height(self, frame):
        """
        偵測球網高度來計算 pixel_to_meter_ratio。
        球網中央高度 = 0.914m。
        成功回傳 pixel_to_meter (float)，失敗回傳 None。

        策略：
        1. 取畫面中央水平帶（垂直 20%~80%）
        2. 找白色頂部膠帶（最突出的長水平白線）
        3. 從白線往下找網面底部（顯著亮度下降處）
        4. 用高度差換算比例
        """
        h, w = frame.shape[:2]

        # 只看中央 40% 寬度、垂直 20~80% 的區域（球網通常在這裡）
        x1 = int(w * 0.30)
        x2 = int(w * 0.70)
        y1 = int(h * 0.20)
        y2 = int(h * 0.80)
        roi = frame[y1:y2, x1:x2]

        # HSV 白色遮罩
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv_roi,
                                 np.array([0,   0, 170]),
                                 np.array([180, 45, 255]))

        # 每列加總白色像素，找最多白色的列 = 頂部白色膠帶
        row_white = white_mask.sum(axis=1)  # shape: (roi_h,)
        roi_h = roi.shape[0]
        min_white_pixels = (x2 - x1) * 0.35  # 至少佔 ROI 寬度 35%
        candidates = np.where(row_white > min_white_pixels * 255)[0]

        if len(candidates) == 0:
            return None

        net_top_roi = int(candidates.mean())  # ROI 內的 y 座標

        # 從頂部往下找網面底部：白色消失且顏色變深
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        net_bottom_roi = None
        search_start = net_top_roi + 5
        search_end   = min(roi_h, net_top_roi + int(roi_h * 0.6))

        for y in range(search_start, search_end):
            row_brightness = float(gray_roi[y, :].mean())
            # 亮度比頂部白線顯著下降，且白色像素很少 → 底部
            if row_brightness < 80 and row_white[y] < min_white_pixels * 255 * 0.2:
                net_bottom_roi = y
                break

        # fallback：找白色像素明顯減少的位置
        if net_bottom_roi is None:
            for y in range(search_start, search_end):
                if row_white[y] < min_white_pixels * 255 * 0.1:
                    net_bottom_roi = y
                    break

        if net_bottom_roi is None:
            return None

        net_height_px = net_bottom_roi - net_top_roi
        if net_height_px < 5:
            return None

        # 合理性檢查：球網高度佔畫面高度 3%~40%
        ratio = net_height_px / h
        if not (0.03 < ratio < 0.40):
            return None

        # 0.914m = 球網中央高度
        pixel_to_meter = 0.914 / net_height_px
        return pixel_to_meter

    def _calibrate_from_nearest_baseline(self, frame) -> bool:
        """
        方法 A2：在畫面下半部找最長的近水平白線作為近側底線（雙打 = 10.97m），
        直接算 pixel_to_meter。
        適合底線後方拍攝，此時側邊線是斜的，但底線是水平的。
        """
        h, w = frame.shape[:2]

        # 只看下半部（底線通常在畫面 50%~90% 高度之間）
        roi_y = int(h * 0.50)
        roi = frame[roi_y:, :]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv,
                                 np.array([0,   0, 150]),
                                 np.array([180, 55, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
        edges = cv2.Canny(white_mask, 50, 150)

        # 最短線段門檻：底線至少要佔畫面寬度 25%
        min_len = int(w * 0.25)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                                threshold=60,
                                minLineLength=min_len,
                                maxLineGap=25)
        if lines is None:
            return False

        best_len = 0.0
        for seg in lines[:, 0]:
            x1, y1, x2, y2 = seg
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            # 接受近水平線（±20°）
            if angle < 20 or angle > 160:
                seg_len = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                if seg_len > best_len:
                    best_len = seg_len

        # 最長線太短 → 可能沒看到完整底線
        if best_len < w * 0.25:
            return False

        self.pixel_to_meter_ratio = self.court_width / best_len
        print(f'[AutoCalib] 底線長度={best_len:.0f}px → court_width={self.court_width}m '
              f'→ pixel_to_meter={self.pixel_to_meter_ratio:.6f}')
        return True

    def _estimate_court_coverage(self, frame) -> float:
        """
        偵測球場地面顏色（綠/藍/紅土/灰），估算球場水平覆蓋率。
        取畫面中央垂直帶（高度 40%~70%），逐列統計球場色彩像素。
        回傳覆蓋率 float，失敗時回傳 0.70。
        """
        h, w = frame.shape[:2]
        y1, y2 = int(h * 0.40), int(h * 0.70)
        band = frame[y1:y2, :]
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)

        court_mask = np.zeros(band.shape[:2], dtype=np.uint8)
        # 綠色（草地 / 硬地綠）
        court_mask |= cv2.inRange(hsv, np.array([35,  30,  50]), np.array([85, 255, 200]))
        # 藍色（美網 / 澳網硬地）
        court_mask |= cv2.inRange(hsv, np.array([100, 50,  50]), np.array([130, 255, 220]))
        # 紅土（法網）
        court_mask |= cv2.inRange(hsv, np.array([0,   80,  80]), np.array([15,  255, 200]))
        court_mask |= cv2.inRange(hsv, np.array([165, 80,  80]), np.array([180, 255, 200]))
        # 灰藍硬地
        court_mask |= cv2.inRange(hsv, np.array([100, 10, 100]), np.array([140, 60,  220]))

        band_h = y2 - y1
        col_sums = court_mask.sum(axis=0).astype(float) / 255  # 每列白色像素數
        min_px = band_h * 0.25  # 至少 25% 的列要是球場色才算這列有效

        court_cols = np.where(col_sums > min_px)[0]
        if len(court_cols) < w * 0.05:  # 少於 5% 的列有效 → 偵測失敗
            return 0.70

        coverage = (court_cols[-1] - court_cols[0]) / w
        coverage = float(np.clip(coverage, 0.30, 0.95))
        return coverage

    def _detect_court_corners(self, frame):
        """
        用白色線條偵測球場的四個角落。
        回傳 [(x,y), (x,y), (x,y), (x,y)] 或 None。
        """
        h, w = frame.shape[:2]

        # 1. 白色線條遮罩（HSV：低飽和度、高亮度）
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv,
                                 np.array([0,   0, 160]),
                                 np.array([180, 50, 255]))

        # 2. 去雜訊 + 邊緣
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
        edges = cv2.Canny(white_mask, 50, 150)

        # 3. Hough 線段偵測
        min_line_len = int(min(h, w) * 0.12)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                                threshold=60,
                                minLineLength=min_line_len,
                                maxLineGap=15)
        if lines is None or len(lines) < 4:
            return None

        # 4. 依角度分成水平 / 垂直
        horizontal, vertical = [], []
        for x1, y1, x2, y2 in lines[:, 0]:
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 25 or angle > 155:
                horizontal.append((x1, y1, x2, y2))
            elif 65 < angle < 115:
                vertical.append((x1, y1, x2, y2))

        if len(horizontal) < 2 or len(vertical) < 2:
            return None

        # 5. 取最外側的線（以線段中點判斷）
        def midpoint_y(seg): return (seg[1] + seg[3]) / 2
        def midpoint_x(seg): return (seg[0] + seg[2]) / 2

        top_line    = min(horizontal, key=midpoint_y)
        bottom_line = max(horizontal, key=midpoint_y)
        left_line   = min(vertical,   key=midpoint_x)
        right_line  = max(vertical,   key=midpoint_x)

        # 6. 求各線的直線方程，計算四個交點
        def line_eq(seg):
            """回傳 (a, b, c) 使得 ax + by = c"""
            x1, y1, x2, y2 = seg
            a = y2 - y1
            b = x1 - x2
            c = a * x1 + b * y1
            return a, b, c

        def intersect(seg1, seg2):
            a1, b1, c1 = line_eq(seg1)
            a2, b2, c2 = line_eq(seg2)
            det = a1 * b2 - a2 * b1
            if abs(det) < 1e-6:
                return None
            x = (c1 * b2 - c2 * b1) / det
            y = (a1 * c2 - a2 * c1) / det
            return (x, y)

        tl = intersect(top_line,    left_line)
        tr = intersect(top_line,    right_line)
        bl = intersect(bottom_line, left_line)
        br = intersect(bottom_line, right_line)

        if any(c is None for c in [tl, tr, bl, br]):
            return None

        corners = [tl, tr, br, bl]

        # 7. 合理性驗證：四邊形面積 > 畫面的 10%，且不超過 95%
        pts = np.array(corners, dtype=np.float32)
        area = abs(cv2.contourArea(pts))
        frame_area = h * w
        if not (frame_area * 0.10 < area < frame_area * 0.95):
            return None

        # 8. 確保所有角落都在畫面範圍附近（允許超出 20%）
        margin_x, margin_y = w * 0.2, h * 0.2
        for cx, cy in corners:
            if not (-margin_x < cx < w + margin_x and
                    -margin_y < cy < h + margin_y):
                return None

        return corners

    def calibrate_from_player_height(self, pose_data_all: list, frame_height: int,
                                      assumed_height_m: float = 1.75) -> bool:
        """
        Method D：用球員身體像素高度推算 pixel_to_meter_ratio。
        預設球員身高 1.75m（業餘平均），取多幀中位數降低誤差。
        成功時設定 self.pixel_to_meter_ratio 並回傳 True。
        """
        heights_px = []
        for pd in pose_data_all:
            kpts = pd['pose']['keypoints']

            # 頭頂：取 nose / left_eye / right_eye 中 y 最小的（y 小 = 畫面上方）
            head_y = None
            for key in ('nose', 'left_eye', 'right_eye'):
                pt = kpts.get(key, {})
                if pt.get('visible'):
                    head_y = pt['y'] if head_y is None else min(head_y, pt['y'])

            # 腳踝：取 left_ankle / right_ankle 中 y 最大的
            ankle_y = None
            for key in ('left_ankle', 'right_ankle'):
                pt = kpts.get(key, {})
                if pt.get('visible'):
                    ankle_y = pt['y'] if ankle_y is None else max(ankle_y, pt['y'])

            if head_y is None or ankle_y is None:
                continue

            h_px = ankle_y - head_y
            # 合理性：球員高度應佔畫面 15%~90%
            if 0.15 < h_px / frame_height < 0.90 and h_px > 10:
                heights_px.append(h_px)

        if len(heights_px) < 3:
            return False

        median_h = float(np.median(heights_px))
        self.pixel_to_meter_ratio = assumed_height_m / median_h
        print(f'[AutoCalib] 球員身高校正成功，中位高度={median_h:.0f}px，'
              f'pixel_to_meter={self.pixel_to_meter_ratio:.6f}')
        return True

    def _calibrate_from_ball_size(self, tracking_results) -> bool:
        """
        Method C：用偵測到的網球像素大小推算 pixel_to_meter_ratio。
        ITF 標準網球直徑 = 6.7 cm = 0.067 m。
        取中位數來排除透視變形的離群值。
        成功時設定 self.pixel_to_meter_ratio 並回傳 True。
        """
        BALL_DIAMETER_M = 0.067

        ball_positions = tracking_results.get('ball_positions', [])
        video_info = tracking_results.get('video_info', {})
        frame_width = video_info.get('width', 1920)

        diameters_px = []
        for frame_data in ball_positions:
            for det in frame_data.get('detections', []):
                size = det.get('size')
                bbox = det.get('bbox')

                if size and len(size) == 2:
                    w_px, h_px = float(size[0]), float(size[1])
                    d_px = (w_px + h_px) / 2
                elif bbox and len(bbox) == 4:
                    # bbox 可能是 [x1,y1,x2,y2] 或 [x,y,w,h]
                    if bbox[2] > bbox[0] + 1 and bbox[3] > bbox[1] + 1:
                        d_px = (abs(bbox[2] - bbox[0]) + abs(bbox[3] - bbox[1])) / 2
                    else:
                        d_px = (float(bbox[2]) + float(bbox[3])) / 2
                else:
                    continue

                # 合理性過濾：球直徑應佔畫面寬度 0.3%~5%
                ratio = d_px / frame_width
                if 0.003 < ratio < 0.05:
                    diameters_px.append(d_px)

        if len(diameters_px) < 5:
            return False

        median_d = float(np.median(diameters_px))
        if median_d < 2:
            return False

        self.pixel_to_meter_ratio = BALL_DIAMETER_M / median_d
        print(f'[AutoCalib] 網球直徑校正成功，中位直徑={median_d:.1f}px，'
              f'pixel_to_meter={self.pixel_to_meter_ratio:.6f}')
        return True

    def calibrate_with_court_markers(self, frame, court_corners):
        """
        使用場地標記進行標定 (程式碼保持不變)
        """
        if len(court_corners) < 4:
            return False
        
        pixel_width = euclidean(court_corners[0], court_corners[1])
        pixel_length = euclidean(court_corners[1], court_corners[2])
        
        meter_per_pixel_width = self.court_width / pixel_width
        meter_per_pixel_length = self.court_length / pixel_length
        
        self.pixel_to_meter_ratio = (meter_per_pixel_width + meter_per_pixel_length) / 2
        
        print(f"標定完成，像素到米的比例: {self.pixel_to_meter_ratio:.6f}")
        return True
    
    def analyze_ball_bounce(self, trajectory):
        """
        分析網球彈跳 (程式碼保持不變)
        """
        if not trajectory or len(trajectory['positions']) < 10:
            return []
        
        positions = trajectory['positions']
        y_coords = [pos[1] for pos in positions]
        
        bounces = []
        for i in range(2, len(y_coords) - 2):
            if (y_coords[i] > y_coords[i-1] and y_coords[i] > y_coords[i+1] and
                y_coords[i] > y_coords[i-2] and y_coords[i] > y_coords[i+2]):
                
                bounces.append({
                    'frame': i,
                    'position': positions[i],
                    'height': y_coords[i]
                })
        
        return bounces
    
    def calculate_trajectory_statistics(self, trajectory):
        """
        計算軌跡統計信息 (程式碼保持不變)
        """
        if not trajectory or len(trajectory['positions']) < 2:
            return {}
        
        positions = trajectory['positions']
        
        total_distance = 0
        for i in range(1, len(positions)):
            distance = euclidean(positions[i-1], positions[i])
            total_distance += distance
        
        straight_distance = euclidean(positions[0], positions[-1])
        
        curvature = total_distance / straight_distance if straight_distance > 0 else 1
        
        return {
            'total_distance': total_distance,
            'straight_distance': straight_distance,
            'curvature': curvature,
            'start_position': positions[0],
            'end_position': positions[-1]
        }