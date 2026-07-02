import axios from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000/api';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
});

// ─────────────────────────────────────────────
// 型別定義
// ─────────────────────────────────────────────

export interface VideoInfo {
  duration: number;
  fps: number;
  width: number;
  height: number;
  frame_count: number;
}

export interface UploadResponse {
  success: boolean;
  file_id?: string;
  filename?: string;
  video_info?: VideoInfo;
  error?: string;
}

export interface Shot {
  frame: number;
  timestamp: number;
  type: 'forehand' | 'backhand';
  side: 'left' | 'right';
  confidence: number;
  ball_contact_frame: number;
  swing_velocity: number;
  pose_score?: number;
  pose_analysis?: {
    body_rotation: number;
    arm_extension: number;
    wrist_height: number;
    balance_score: number;
    swing_angle: number;
  };
}

export interface SpeedDistribution {
  range: string;
  count: number;
  percentage: number;
}

export interface TrajectorySpeed {
  trajectory_id: number;
  speeds: number[];
  max_speed: number;
  avg_speed: number;
  initial_speed_pixel?: number;
}

/** 球追蹤模組的回傳結構（替換原本的 any）。 */
export interface TrackingResults {
  video_info: {
    fps: number;
    width: number;
    height: number;
    total_frames: number;
  };
  ball_positions: Array<{
    frame_number: number;
    timestamp: number;
    detections: Array<{
      center: [number, number];
      bbox: [number, number, number, number];
      confidence: number;
      size: [number, number];
    }>;
  }>;
  trajectories: Array<{
    id: number;
    start_frame: number;
    end_frame: number;
    duration: number;
    positions: Array<[number, number]>;
    velocities: number[];
    avg_velocity: number;
    max_velocity: number;
    trajectory_length: number;
  }>;
  stability_score: number;
  pose_enabled: boolean;
}

export interface AnalysisResults {
  file_id: string;
  timestamp: string;
  original_filename?: string;
  person_name?: string;
  tracking: TrackingResults;
  shots: {
    shots: Shot[];
    total_shots: number;
    forehand_count: number;
    backhand_count: number;
    average_hit_height: number;
    average_hit_angle: number;
    pose_available: boolean;
    pose_analysis: {
      avg_body_rotation: number;
      avg_arm_extension: number;
      avg_knee_bend: number;
      avg_balance_score: number;
      dominant_side: 'left' | 'right' | null;
      pose_detected_frames: number;
    };
  };
  speed: {
    max_speed: number;
    avg_speed: number;
    max_speed_kmh: number;
    avg_speed_kmh: number;
    max_initial_speed_kmh: number;
    avg_initial_speed_kmh: number;
    calibration_method: string;
    calibration_required: boolean;
    calibration_info?: {
      pixel_to_meter_ratio: number;
      calibration_method: string;
    };
    speed_distribution: SpeedDistribution[];
    trajectory_speeds: TrajectorySpeed[];
  };
  summary: {
    total_shots: number;
    forehand_count: number;
    backhand_count: number;
    max_speed: number;
    avg_speed: number;
    stabilityScore: number;
    hitHeight: number;
    hitAngle: number;
    initial_speed: number;
    speed_calibration_required: boolean;
    pose_available: boolean;
    pose_score: number;
    body_rotation: number;
    arm_extension: number;
    knee_bend: number;
    balance_score: number;
    dominant_side: 'left' | 'right' | null;
    pose_detected_frames: number;
  };
}

export interface BatchUploadFileResult {
  index: number;
  success: boolean;
  file_id?: string;
  filename?: string;
  person_name?: string;
  error?: string;
}

export interface SingleVideoResult extends AnalysisResults {
  initialVelocity: number;
  hitHeight: number;
  hitAngle: number;
  stabilityScore: number;
  swingSpeed: number;
  fileName: string;
  personName: string;
}

export interface AnalysisBatchData {
  personName: string;
  batchId: string;
  results: SingleVideoResult[];
}

// ─────────────────────────────────────────────
// 上傳
// ─────────────────────────────────────────────

export const uploadVideo = async (
  file: File,
  personName: string,
  dominantHand: 'left' | 'right' = 'right',
  onProgress?: (progress: number) => void,
): Promise<UploadResponse> => {
  const formData = new FormData();
  formData.append('video', file, file.name);
  if (personName) {
    formData.append('person_name', personName);
  }
  formData.append('dominant_hand', dominantHand);

  try {
    const response = await api.post('/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: (e) => {
        if (e.total && onProgress) onProgress((e.loaded / e.total) * 100);
      },
    });
    return response.data;
  } catch (error: any) {
    return {
      success: false,
      error: error.response?.data?.error || '網路連線或伺服器上傳處理失敗',
    };
  }
};

/** 每個檔案攜帶各自的 personName，後端逐一儲存。 */
export const uploadBatchVideos = async (
  files: { file: File; personName: string }[],
  onProgress?: (progress: number) => void,
): Promise<{ success: boolean; batchId: string; results: BatchUploadFileResult[] }> => {
  if (files.length === 0) throw new Error('沒有影片檔案可以上傳');

  const formData = new FormData();
  files.forEach((item, index) => {
    if (item.file?.name) {
      formData.append(`video_${index}`, item.file, item.file.name);
      // 每個檔案對應各自的人名
      formData.append(`person_name_${index}`, item.personName || '未命名球員');
    }
  });

  try {
    const response = await api.post('/multi-upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: (e) => {
        if (e.total && onProgress) onProgress((e.loaded / e.total) * 100);
      },
    });
    return response.data;
  } catch (error: any) {
    throw new Error(error.response?.data?.error || '批量上傳失敗');
  }
};

// ─────────────────────────────────────────────
// 分析（polling 機制）
// ─────────────────────────────────────────────

const POLL_INTERVAL_MS = 2000;

/**
 * 啟動單一影片分析並輪詢直到完成。
 * @param onStatusChange 每次輪詢時呼叫，傳入當前 status 字串
 */
export const analyzeVideo = async (
  fileId: string,
  onStatusChange?: (status: string) => void,
): Promise<AnalysisResults> => {
  // 1. 啟動分析（後端立即回傳 202）
  const startResp = await api.post(`/analyze/${fileId}`, null);
  if (!startResp.data.success) {
    throw new Error(startResp.data.error || '無法啟動分析');
  }

  // 2. 輪詢狀態直到 completed 或 failed
  while (true) {
    await new Promise<void>((resolve) => setTimeout(resolve, POLL_INTERVAL_MS));

    const statusResp = await api.get(`/analyze-status/${fileId}`);
    const { status, results, error } = statusResp.data as {
      status: string;
      results?: AnalysisResults;
      error?: string;
    };

    if (onStatusChange) onStatusChange(status);

    if (status === 'completed' && results) return results;
    if (status === 'failed') throw new Error(error || '分析失敗');
    // status === 'processing' → 繼續等待
  }
};

/**
 * 啟動批次分析並輪詢直到整批完成。
 * @param onStatusChange 每次輪詢時呼叫
 */
export const analyzeBatchVideos = async (
  batchId: string,
  onStatusChange?: (status: string) => void,
): Promise<{ success: boolean }> => {
  const startResp = await api.post(`/analyze-batch/${batchId}`, null);
  if (!startResp.data.success) {
    throw new Error(startResp.data.error || '無法啟動批次分析');
  }

  while (true) {
    await new Promise<void>((resolve) => setTimeout(resolve, POLL_INTERVAL_MS));

    const batchResp = await api.get(`/batch-results/${batchId}`);
    const data = batchResp.data as AnalysisBatchData & { status?: string };

    if (onStatusChange) onStatusChange(data.status ?? 'processing');

    // 所有個別 file 都完成（analyzed 或 failed）才結束輪詢
    const allDone = (data.results ?? []).every(
      (r: any) => r.status === 'analyzed' || r.status === 'failed',
    );
    if (allDone) return { success: true };
  }
};

// ─────────────────────────────────────────────
// 讀取結果
// ─────────────────────────────────────────────

export const getResults = async (fileId: string): Promise<AnalysisResults> => {
  try {
    const response = await api.get(`/results/${fileId}`);
    return response.data;
  } catch (error: any) {
    throw new Error(error.response?.data?.error || '獲取結果失敗');
  }
};

export const getBatchResults = async (batchId: string): Promise<AnalysisBatchData> => {
  try {
    const response = await api.get(`/batch-results/${batchId}`);
    return response.data;
  } catch (error: any) {
    throw new Error(error.response?.data?.error || '獲取批次結果失敗');
  }
};

// ─────────────────────────────────────────────
// URL 輔助 / 健康檢查
// ─────────────────────────────────────────────

export const getPlayerHistory = async (personName: string): Promise<AnalysisBatchData> => {
  try {
    const response = await api.get(`/analysis/player/${encodeURIComponent(personName)}`);
    return response.data;
  } catch (error: any) {
    throw new Error(error.response?.data?.error || '獲取球員歷史失敗');
  }
};

export const getSavedPoses = async (fileId: string): Promise<any> => {
  const response = await api.get(`/poseaug/poses/${fileId}`);
  return response.data;
};

export const extractPoseFromFileId = async (
  fileId: string,
  maxFrames = 50,
  frameSkip = 3,
): Promise<any> => {
  const formData = new FormData();
  formData.append('max_frames', String(maxFrames));
  formData.append('frame_skip', String(frameSkip));
  const response = await api.post(`/poseaug/extract-from-fileid/${fileId}`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    timeout: 120000,
  });
  return response.data;
};

export const getVideoUrl = (fileId: string): string =>
  `${API_BASE_URL}/video/${fileId}`;

export const getProcessedVideoUrl = (fileId: string): string =>
  `${API_BASE_URL}/processed-video/${fileId}?t=${Date.now()}`;

export const healthCheck = async (): Promise<{ status: string; timestamp: string }> => {
  try {
    const response = await api.get('/health');
    return response.data;
  } catch {
    throw new Error('無法連接到後端服務');
  }
};

export default api;
