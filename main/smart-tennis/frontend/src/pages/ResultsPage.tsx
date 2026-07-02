import React, { useState, useEffect, useRef, useMemo } from 'react';
import { useParams } from 'react-router-dom';
import { Chart as ChartJS, CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend, BarElement } from 'chart.js';
import { Line, Bar } from 'react-chartjs-2';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Line as ThreeLine } from '@react-three/drei';
import {
  Radar, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
  ResponsiveContainer,
} from 'recharts';
import axios from 'axios';
import { getResults, getVideoUrl, getProcessedVideoUrl, getPlayerHistory, extractPoseFromFileId, getSavedPoses, AnalysisResults } from '../services/api';

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, BarElement, Title, Tooltip, Legend);

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000/api';

// ─── recharts workaround ───
const AnyRadarChart = RadarChart as any;
const AnyPolarGrid = PolarGrid as any;
const AnyPolarAngleAxis = PolarAngleAxis as any;
const AnyPolarRadiusAxis = PolarRadiusAxis as any;
const AnyRadar = Radar as any;

// ─── 3D Skeleton components ───

// COCO-17 骨骼連接，附帶顏色分區
const SKELETON_BONES: { pair: [number, number]; color: string }[] = [
  // 頭部
  { pair: [0, 1], color: '#facc15' }, { pair: [0, 2], color: '#facc15' },
  { pair: [1, 3], color: '#facc15' }, { pair: [2, 4], color: '#facc15' },
  // 軀幹
  { pair: [5, 6], color: '#60a5fa' }, { pair: [5, 11], color: '#60a5fa' },
  { pair: [6, 12], color: '#60a5fa' }, { pair: [11, 12], color: '#60a5fa' },
  // 左側（球員自身左）
  { pair: [5, 7], color: '#34d399' }, { pair: [7, 9], color: '#34d399' },
  { pair: [11, 13], color: '#34d399' }, { pair: [13, 15], color: '#34d399' },
  // 右側
  { pair: [6, 8], color: '#f87171' }, { pair: [8, 10], color: '#f87171' },
  { pair: [12, 14], color: '#f87171' }, { pair: [14, 16], color: '#f87171' },
];

const Skeleton3D: React.FC<{ pose: number[][]; alpha?: number }> = ({ pose, alpha = 1 }) => {
  if (!pose || pose.length !== 17) return null;
  return (
    <group>
      {pose.map((point, idx) => {
        if (!point || point.length < 3) return null;
        return (
          <mesh key={`kp-${idx}`} position={[point[0], point[1], point[2]]}>
            <sphereGeometry args={[0.025, 12, 12]} />
            <meshStandardMaterial color="#ffffff" transparent opacity={alpha} />
          </mesh>
        );
      })}
      {SKELETON_BONES.map(({ pair: [s, e], color }, idx) => {
        const start = pose[s];
        const end = pose[e];
        if (!start || !end || start.length < 3 || end.length < 3) return null;
        return (
          <ThreeLine
            key={`bone-${idx}`}
            points={[[start[0], start[1], start[2]], [end[0], end[1], end[2]]]}
            color={color}
            lineWidth={3}
            transparent
            opacity={alpha}
          />
        );
      })}
    </group>
  );
};

const AnimatedSkeleton: React.FC<{
  poses: number[][][];
  playing: boolean;
  fps: number;
}> = ({ poses, playing, fps }) => {
  const [idx, setIdx] = useState(0);
  const lastTime = useRef(0);
  useFrame((state) => {
    if (!playing || poses.length === 0) return;
    const now = state.clock.getElapsedTime();
    if (now - lastTime.current >= 1 / fps) {
      lastTime.current = now;
      setIdx((prev) => (prev + 1) % poses.length);
    }
  });
  if (poses.length === 0) return null;
  return <Skeleton3D pose={poses[idx]} alpha={1} />;
};

// ─── Main Component ───

const ResultsPage: React.FC = () => {
  const { fileId } = useParams<{ fileId: string }>();
  const [results, setResults] = useState<AnalysisResults | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState('summary');

  // PoseAug state
  const [poses, setPoses] = useState<any[]>([]);
  const [poseLoading, setPoseLoading] = useState(false);
  const [poseError, setPoseError] = useState<string | null>(null);
  const [frameIdx, setFrameIdx] = useState(0);
  const [augFrames, setAugFrames] = useState<any[] | null>(null);
  const [augLoading, setAugLoading] = useState(false);
  const [numAug, setNumAug] = useState(5);
  const [playing, setPlaying] = useState(false);
  const [showAug, setShowAug] = useState(true);

  // Dashboard state
  const [playerHistory, setPlayerHistory] = useState<any[]>([]);

  const poseVideoRef = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    if (fileId) {
      loadResults(fileId);
      // 自動載入分析時預產的姿態資料
      getSavedPoses(fileId)
        .then((data: any) => { if (data.success && data.poses?.length > 0) setPoses(data.poses); })
        .catch(() => {/* 尚未產生，忽略 */});
    }
  }, [fileId]);

  // Load player history when person_name is available
  useEffect(() => {
    if (results?.person_name) {
      getPlayerHistory(results.person_name)
        .then((data: any) => setPlayerHistory(data.results ?? []))
        .catch(() => setPlayerHistory([]));
    }
  }, [results?.person_name]);

  const loadResults = async (id: string) => {
    try {
      setLoading(true);
      const data = await getResults(id);
      setResults(data);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  // ─── PoseAug helpers ───

  const applyRoot = (pose: number[][], root?: number[]): number[][] => {
    if (!root || root.length < 3) return pose;
    return pose.map((kp) => [kp[0] + root[0], kp[1] + root[1], kp[2] + root[2]]);
  };

  const currentPose3d: number[][] | null = poses.length > 0
    ? applyRoot(poses[frameIdx]?.pose_3d, poses[frameIdx]?.root_position)
    : null;

  const augPoses3d: number[][][] = useMemo(() => {
    if (!augFrames || augFrames.length === 0) return [];
    return augFrames.flatMap((f: any) =>
      (f.augmented_poses ?? []).map((ap: number[][]) => ap)
    );
  }, [augFrames]);

  // 影片暫停或 seek 完成時才同步骨架（避免播放中每秒觸發多次 setState 拖慢影片）
  const syncSkeletonToVideo = () => {
    const v = poseVideoRef.current;
    if (!v || poses.length === 0) return;
    const t = v.currentTime;
    let closest = 0;
    let minDiff = Infinity;
    for (let i = 0; i < poses.length; i++) {
      const diff = Math.abs((poses[i].timestamp ?? 0) - t);
      if (diff < minDiff) { minDiff = diff; closest = i; }
    }
    if (closest !== frameIdx) setFrameIdx(closest);
  };

  // 使用者拖滑桿時 seek 影片（影片播放中則跳過，避免與 onTimeUpdate 形成迴圈）
  const seekVideoFromSlider = (newIdx: number) => {
    setFrameIdx(newIdx);
    const v = poseVideoRef.current;
    if (!v || v.paused === false) return;  // 播放中不要主動 seek
    const ts = poses[newIdx]?.timestamp;
    if (typeof ts === 'number' && Math.abs(v.currentTime - ts) > 0.05) {
      v.currentTime = ts;
    }
  };

  const extractPoses = async () => {
    if (!fileId) return;
    setPoseLoading(true);
    setPoseError(null);
    setPoses([]);
    setAugFrames(null);
    try {
      const data = await extractPoseFromFileId(fileId, 50, 3);
      if (data.success) {
        setPoses(data.poses);
        setFrameIdx(0);
      } else {
        setPoseError(data.error || '提取失敗');
      }
    } catch (e: any) {
      setPoseError(e.message || '提取失敗');
    } finally {
      setPoseLoading(false);
    }
  };

  const runAugmentation = async () => {
    if (poses.length === 0) return;
    setAugLoading(true);
    try {
      const resp = await axios.post(
        `${API_BASE_URL}/poseaug/gan-batch-augment`,
        { poses: poses.map((p: any) => p.pose_3d), num_augmentations_per_pose: numAug, include_rt: false },
        { timeout: 300000 }
      );
      if (resp.data.success) {
        setAugFrames(resp.data.augmented_frames);
      } else {
        setPoseError(resp.data.error || '增強失敗');
      }
    } catch (e: any) {
      setPoseError(e.message);
    } finally {
      setAugLoading(false);
    }
  };

  // ─── Dashboard helpers ───

  const radarData = (summary: AnalysisResults['summary']) => [
    { subject: '穩定度', A: Math.min(summary.stabilityScore, 100), fullMark: 100 },
    { subject: '最高速度', A: summary.max_speed ?? 0, fullMark: 200 },
    { subject: '高度控制', A: Math.min((summary.hitHeight ?? 0) * 40, 100), fullMark: 100 },
    { subject: '角度控制', A: Math.max(100 - Math.abs(summary.hitAngle ?? 0) * 5, 0), fullMark: 100 },
  ];

  // ─── Render ───

  if (loading) {
    return (
      <div className="text-center py-12">
        <div className="text-6xl mb-4">⏳</div>
        <h2 className="text-xl font-semibold">載入結果中...</h2>
      </div>
    );
  }

  if (error || !results) {
    return (
      <div className="text-center py-12">
        <div className="text-red-600 text-6xl mb-4">❌</div>
        <h2 className="text-xl font-semibold mb-4">無法載入結果</h2>
        <p className="text-gray-600">{error}</p>
      </div>
    );
  }

  const pixelToMeter = results.speed.calibration_info?.pixel_to_meter_ratio ?? 0;
  const speedChartData = {
    labels: results.speed.trajectory_speeds.map((_, i) => `軌跡 ${i + 1}`),
    datasets: [
      {
        label: '最大速度 (km/h)',
        data: results.speed.trajectory_speeds.map(t =>
          pixelToMeter > 0 ? parseFloat((t.max_speed * pixelToMeter * 3.6).toFixed(1)) : 0
        ),
        borderColor: 'rgb(75, 192, 192)',
        backgroundColor: 'rgba(75, 192, 192, 0.2)',
      }
    ]
  };

  const shotDistributionData = {
    labels: ['正手', '反手'],
    datasets: [
      {
        data: [results.shots.forehand_count, results.shots.backhand_count],
        backgroundColor: ['rgba(54, 162, 235, 0.8)', 'rgba(255, 99, 132, 0.8)'],
      }
    ]
  };

  const tabs = [
    { id: 'summary', label: '📈 總結' },
    { id: 'shots', label: '🏸 擊球分析' },
    { id: 'speed', label: '⚡ 速度分析' },
    { id: 'videos', label: '🎥 影片' },
    { id: 'poseaug', label: '🦴 姿態增強' },
    { id: 'dashboard', label: '📊 儀表板' },
  ];

  return (
    <div className="max-w-6xl mx-auto">
      <div className="text-center mb-8">
        <h1 className="text-4xl font-bold text-gray-800 mb-4">📊 分析結果</h1>
        {results.original_filename && (
          <p className="text-base text-gray-500 mb-1">📁 {results.original_filename}</p>
        )}
        {results.person_name && (
          <p className="text-sm text-gray-400 mb-1">👤 {results.person_name}</p>
        )}
        <p className="text-lg text-gray-600">您的網球影片分析已完成</p>
      </div>

      {/* 標籤頁 */}
      <div className="mb-6">
        <nav className="flex space-x-4 border-b overflow-x-auto">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`py-2 px-1 border-b-2 font-medium text-sm whitespace-nowrap ${
                activeTab === tab.id
                  ? 'border-blue-500 text-blue-600'
                  : 'border-transparent text-gray-500 hover:text-gray-700 hover:border-gray-300'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </nav>
      </div>

      {/* ── 總結 ── */}
      {activeTab === 'summary' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
            <div className="bg-white p-6 rounded-lg shadow-md text-center">
              <div className="text-3xl font-bold text-blue-600">{results.summary.total_shots}</div>
              <div className="text-gray-600">總擊球數</div>
            </div>
            <div className="bg-white p-6 rounded-lg shadow-md text-center">
              <div className="text-3xl font-bold text-green-600">{results.summary.forehand_count}</div>
              <div className="text-gray-600">正手</div>
            </div>
            <div className="bg-white p-6 rounded-lg shadow-md text-center">
              <div className="text-3xl font-bold text-red-600">{results.summary.backhand_count}</div>
              <div className="text-gray-600">反手</div>
            </div>
            <div className="bg-white p-6 rounded-lg shadow-md text-center">
              <div className="text-3xl font-bold text-purple-600">
                {(results.speed.max_speed_kmh ?? 0).toFixed(1)}
                {results.speed.calibration_method === 'estimated' && (
                  <span className="text-xs font-normal text-yellow-600 ml-1">*估算</span>
                )}
              </div>
              <div className="text-gray-600">最高速度 (km/h)</div>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-white p-6 rounded-lg shadow-md">
              <h3 className="text-lg font-semibold mb-4">正反手分佈</h3>
              <Bar data={shotDistributionData} options={{ responsive: true }} />
            </div>
            <div className="bg-white p-6 rounded-lg shadow-md">
              <h3 className="text-lg font-semibold mb-4">軌跡速度</h3>
              <Line data={speedChartData} options={{ responsive: true }} />
            </div>
          </div>
        </div>
      )}

      {/* ── 擊球分析 ── */}
      {activeTab === 'shots' && (
        <div className="bg-white p-6 rounded-lg shadow-md">
          <h3 className="text-lg font-semibold mb-4">擊球詳細分析</h3>
          {results.shots.shots.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="min-w-full table-auto">
                <thead>
                  <tr className="bg-gray-50">
                    <th className="px-4 py-2 text-left">時間</th>
                    <th className="px-4 py-2 text-left">類型</th>
                    <th className="px-4 py-2 text-left">方向</th>
                    <th className="px-4 py-2 text-left">信心分數</th>
                  </tr>
                </thead>
                <tbody>
                  {results.shots.shots.map((shot, index) => (
                    <tr key={index} className="border-b">
                      <td className="px-4 py-2">{shot.timestamp.toFixed(2)}s</td>
                      <td className="px-4 py-2">
                        <span className={`px-2 py-1 rounded text-sm ${
                          shot.type === 'forehand' ? 'bg-green-100 text-green-800' : 'bg-red-100 text-red-800'
                        }`}>
                          {shot.type === 'forehand' ? '正手' : '反手'}
                        </span>
                      </td>
                      <td className="px-4 py-2">{shot.side === 'left' ? '左側' : '右側'}</td>
                      <td className="px-4 py-2">{(shot.confidence * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-gray-600">未檢測到擊球動作</p>
          )}
        </div>
      )}

      {/* ── 速度分析 ── */}
      {activeTab === 'speed' && (
        <div className="space-y-6">
          {results.tracking.video_info.fps < 50 && (
            <div className="bg-orange-50 border border-orange-300 rounded-lg p-4 text-orange-800 text-sm">
              <strong>幀率限制：</strong>影片幀率 {results.tracking.video_info.fps.toFixed(0)} fps，
              研究顯示 30fps 速度準確度約 22.5%，60fps 才能達到 93%。
              建議以 60fps 以上拍攝以獲得可靠速度數據。
            </div>
          )}
          {results.speed.calibration_method === 'calibrated' && (
            <div className="bg-green-50 border border-green-300 rounded-lg p-4 text-green-800 text-sm">
              <strong>已標定：</strong>偵測到球場線，速度誤差約 ±5%。
            </div>
          )}
          {results.speed.calibration_method === 'ball_diameter' && (
            <div className="bg-blue-50 border border-blue-300 rounded-lg p-4 text-blue-800 text-sm">
              <strong>提示：</strong>以偵測到的網球直徑（6.7cm）自動校正，誤差約 ±5%。
            </div>
          )}
          {results.speed.calibration_method === 'estimated' && (
            <div className="bg-yellow-50 border border-yellow-300 rounded-lg p-4 text-yellow-800 text-sm">
              <strong>注意：</strong>無法偵測球場線，速度為估算值，誤差可能 ±30%以上。
            </div>
          )}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="bg-white p-6 rounded-lg shadow-md text-center">
              <div className="text-2xl font-bold text-blue-600">
                {(results.speed.max_speed_kmh ?? 0).toFixed(1)}
                {results.speed.calibration_method === 'estimated' && (
                  <span className="text-sm font-normal text-yellow-600 ml-1">*估算</span>
                )}
              </div>
              <div className="text-gray-600">最高速度 (km/h)</div>
            </div>
            <div className="bg-white p-6 rounded-lg shadow-md text-center">
              <div className="text-2xl font-bold text-green-600">
                {(results.speed.avg_speed_kmh ?? 0).toFixed(1)}
                {results.speed.calibration_method === 'estimated' && (
                  <span className="text-sm font-normal text-yellow-600 ml-1">*估算</span>
                )}
              </div>
              <div className="text-gray-600">平均速度 (km/h)</div>
            </div>
            <div className="bg-white p-6 rounded-lg shadow-md text-center">
              <div className="text-2xl font-bold text-purple-600">
                {results.speed.trajectory_speeds.length}
              </div>
              <div className="text-gray-600">追蹤到的軌跡</div>
            </div>
          </div>
          <div className="bg-white p-6 rounded-lg shadow-md">
            <h3 className="text-lg font-semibold mb-4">速度趨勢 (km/h)</h3>
            {results.speed.trajectory_speeds.length > 0 && pixelToMeter > 0 ? (
              <Line
                data={{
                  labels: results.speed.trajectory_speeds.flatMap((t, ti) =>
                    t.speeds.map((_, si) => `T${ti + 1}-${si + 1}`)
                  ),
                  datasets: [{
                    label: '速度 (km/h)',
                    data: results.speed.trajectory_speeds.flatMap(t =>
                      t.speeds.map(s => parseFloat((s * pixelToMeter * 3.6).toFixed(1)))
                    ),
                    borderColor: 'rgb(59, 130, 246)',
                    backgroundColor: 'rgba(59, 130, 246, 0.1)',
                    tension: 0.4, pointRadius: 2, fill: true,
                  }]
                }}
                options={{
                  responsive: true,
                  plugins: { legend: { display: false } },
                  scales: { x: { display: false }, y: { title: { display: true, text: 'km/h' } } }
                }}
              />
            ) : (
              <p className="text-gray-600">無速度數據</p>
            )}
          </div>
        </div>
      )}

      {/* ── 影片 ── */}
      {activeTab === 'videos' && fileId && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-white p-6 rounded-lg shadow-md">
              <h3 className="text-lg font-semibold mb-4">原始影片</h3>
              <video controls className="w-full rounded" src={getVideoUrl(fileId)}>
                您的瀏覽器不支援影片播放
              </video>
            </div>
            <div className="bg-white p-6 rounded-lg shadow-md">
              <h3 className="text-lg font-semibold mb-4">處理後影片</h3>
              <video controls className="w-full rounded" src={getProcessedVideoUrl(fileId)}>
                您的瀏覽器不支援影片播放
              </video>
            </div>
          </div>
        </div>
      )}

      {/* ── 姿態增強 ── */}
      {activeTab === 'poseaug' && (
        <div className="space-y-6">
          {/* 提取控制 */}
          <div className="bg-white p-6 rounded-lg shadow-md flex flex-wrap items-center gap-4">
            <button
              onClick={extractPoses}
              disabled={poseLoading}
              className="px-4 py-2 bg-blue-600 text-white rounded-lg font-medium disabled:opacity-50"
            >
              {poseLoading ? '提取中...' : '重新提取 3D 姿態'}
            </button>
            {poses.length > 0 && (
              <>
                <span className="text-sm text-gray-500">已提取 {poses.length} 幀</span>
                <div className="flex items-center gap-2 ml-auto">
                  <label className="text-sm text-gray-600">增強數量</label>
                  <input
                    type="number" min={1} max={20} value={numAug}
                    onChange={(e) => setNumAug(Number(e.target.value))}
                    className="w-16 border rounded px-2 py-1 text-sm"
                  />
                  <button
                    onClick={runAugmentation}
                    disabled={augLoading}
                    className="px-4 py-2 bg-green-600 text-white rounded-lg font-medium disabled:opacity-50"
                  >
                    {augLoading ? '增強中...' : 'GAN 增強'}
                  </button>
                </div>
              </>
            )}
          </div>

          {poseError && (
            <div className="bg-red-50 border border-red-300 rounded-lg p-4 text-red-700 text-sm">{poseError}</div>
          )}

          {poses.length > 0 && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* 3D 骨架檢視器 */}
              <div className="bg-gray-900 rounded-lg shadow-md overflow-hidden">
                <div className="flex justify-between items-center px-4 py-2 bg-gray-800">
                  <span className="text-white text-sm font-medium">
                    3D 骨架 — 幀 {frameIdx + 1}/{poses.length}
                  </span>
                  <button
                    onClick={() => setPlaying(!playing)}
                    className="text-sm px-3 py-1 bg-blue-600 text-white rounded"
                  >
                    {playing ? '暫停' : '播放'}
                  </button>
                </div>
                <div style={{ height: 360 }}>
                  <Canvas camera={{ position: [0, 0.9, 2.2], fov: 55 }}>
                    <ambientLight intensity={0.7} />
                    <directionalLight position={[2, 4, 2]} intensity={1.2} />
                    <OrbitControls target={[0, 0.7, 0]} />
                    {playing ? (
                      <AnimatedSkeleton
                        poses={poses.map((p: any) => applyRoot(p.pose_3d, p.root_position))}
                        playing={playing}
                        fps={10}
                      />
                    ) : (
                      currentPose3d && <Skeleton3D pose={currentPose3d} />
                    )}
                    {/* 增強骨架疊加 */}
                    {showAug && augPoses3d.length > 0 && !playing &&
                      augPoses3d.slice(0, 5).map((ap, i) => (
                        <Skeleton3D key={i} pose={ap} alpha={0.4} />
                      ))
                    }
                    <gridHelper args={[3, 10, '#444', '#333']} />
                  </Canvas>
                </div>
                <div className="px-4 py-2 bg-gray-800">
                  <input
                    type="range" min={0} max={poses.length - 1} value={frameIdx}
                    onChange={(e) => { setPlaying(false); seekVideoFromSlider(Number(e.target.value)); }}
                    className="w-full"
                  />
                </div>
              </div>

              {/* 處理後影片（與骨架同步） */}
              <div className="bg-gray-900 rounded-lg shadow-md overflow-hidden">
                <div className="px-4 py-2 bg-gray-800 text-white text-sm font-medium">
                  處理後影片
                </div>
                {fileId && (
                  <video
                    ref={poseVideoRef}
                    controls
                    onPause={syncSkeletonToVideo}
                    onSeeked={syncSkeletonToVideo}
                    className="w-full"
                    style={{ maxHeight: 360 }}
                    src={getProcessedVideoUrl(fileId)}
                  >
                    您的瀏覽器不支援影片播放
                  </video>
                )}
                <div className="px-4 py-2 bg-gray-800 text-xs text-gray-400">
                  {poses[frameIdx] && (
                    <span>
                      幀 {poses[frameIdx].frame_number} · {poses[frameIdx].timestamp?.toFixed(2)}s
                      {poses[frameIdx].hand_info && (
                        <span className="ml-2">· 球拍手: {poses[frameIdx].hand_info.matched_hand === 'right' ? '右手' : '左手'}</span>
                      )}
                    </span>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* 增強結果（有資料時才顯示） */}
          {poses.length > 0 && augFrames && (
            <div className="bg-white p-6 rounded-lg shadow-md">
              <h3 className="text-lg font-semibold mb-4">增強結果</h3>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
                <div className="text-center">
                  <div className="text-2xl font-bold text-green-600">{augPoses3d.length}</div>
                  <div className="text-xs text-gray-500">增強姿態總數</div>
                </div>
                <div className="text-center">
                  <div className="text-2xl font-bold text-blue-600">{augFrames.length}</div>
                  <div className="text-xs text-gray-500">來源幀數</div>
                </div>
              </div>
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={showAug} onChange={(e) => setShowAug(e.target.checked)} />
                <span className="text-sm text-gray-600">在 3D 檢視器中顯示增強骨架（前 5 個）</span>
              </label>
              <p className="text-xs text-gray-400 mt-2">
                GAN 增強會在原始動作基礎上生成多樣化的姿態變體，可用於訓練資料擴增。
              </p>
            </div>
          )}
        </div>
      )}

      {/* ── 儀表板 ── */}
      {activeTab === 'dashboard' && (
        <div className="space-y-6">
          {/* 當前影片雷達圖 */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-white p-6 rounded-lg shadow-md">
              <h3 className="text-lg font-semibold mb-4">本次技術指標</h3>
              <div style={{ height: 280 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <AnyRadarChart data={radarData(results.summary)}>
                    <AnyPolarGrid stroke="#e2e8f0" />
                    <AnyPolarAngleAxis dataKey="subject" tick={{ fill: '#64748b', fontSize: 12, fontWeight: 700 }} />
                    <AnyPolarRadiusAxis angle={30} tick={false} axisLine={false} />
                    <AnyRadar dataKey="A" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.3} strokeWidth={3} />
                  </AnyRadarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* 數據摘要 */}
            <div className="bg-white p-6 rounded-lg shadow-md">
              <h3 className="text-lg font-semibold mb-4">數據摘要</h3>
              <div className="space-y-3">
                {[
                  { label: '最高速度', value: `${(results.speed.max_speed_kmh ?? 0).toFixed(1)} km/h`, color: 'text-orange-500' },
                  { label: '平均速度', value: `${(results.speed.avg_speed_kmh ?? 0).toFixed(1)} km/h`, color: 'text-blue-500' },
                  { label: '總擊球數', value: `${results.summary.total_shots} 次`, color: 'text-green-500' },
                  { label: '正手 / 反手', value: `${results.summary.forehand_count} / ${results.summary.backhand_count}`, color: 'text-purple-500' },
                  { label: '穩定度', value: `${results.summary.stabilityScore.toFixed(1)}%`, color: 'text-teal-500' },
                ].map(({ label, value, color }) => (
                  <div key={label} className="flex justify-between items-center py-2 border-b border-gray-50">
                    <span className="text-gray-600 text-sm">{label}</span>
                    <span className={`font-bold ${color}`}>{value}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* 同球員歷史比較 */}
          {results.person_name && (
            <div className="bg-white p-6 rounded-lg shadow-md">
              <h3 className="text-lg font-semibold mb-4">
                {results.person_name} 的歷史紀錄
                <span className="text-sm text-gray-400 ml-2">({playerHistory.length} 筆)</span>
              </h3>
              {playerHistory.length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="min-w-full table-auto">
                    <thead>
                      <tr className="bg-gray-50">
                        <th className="px-4 py-2 text-left text-sm">影片</th>
                        <th className="px-4 py-2 text-left text-sm">最高速度</th>
                        <th className="px-4 py-2 text-left text-sm">擊球數</th>
                        <th className="px-4 py-2 text-left text-sm">穩定度</th>
                        <th className="px-4 py-2 text-left text-sm">日期</th>
                      </tr>
                    </thead>
                    <tbody>
                      {playerHistory.map((record: any, i: number) => {
                        const isCurrent = record.fileId === fileId;
                        const s = record.data?.summary;
                        return (
                          <tr key={i} className={`border-b ${isCurrent ? 'bg-blue-50' : ''}`}>
                            <td className="px-4 py-2 text-sm">
                              {isCurrent && <span className="mr-1 text-blue-600">▶</span>}
                              {record.fileName}
                            </td>
                            <td className="px-4 py-2 text-sm font-medium">{s?.max_speed ?? '-'} km/h</td>
                            <td className="px-4 py-2 text-sm">{s?.total_shots ?? '-'}</td>
                            <td className="px-4 py-2 text-sm">{s?.stabilityScore?.toFixed(1) ?? '-'}%</td>
                            <td className="px-4 py-2 text-sm text-gray-400">
                              {record.uploadTime ? new Date(record.uploadTime).toLocaleDateString() : '-'}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="text-gray-500 text-sm">尚無其他歷史紀錄</p>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default ResultsPage;
