import React, { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { useNavigate } from 'react-router-dom';
import { uploadVideo } from '../services/api';
import FileSizeErrorModal from '../components/FileSizeErrorModal';

const MAX_SIZE_MB = 500;

const UploadPage: React.FC = () => {
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [personName, setPersonName] = useState('');
  const [dominantHand, setDominantHand] = useState<'left' | 'right'>('right');
  const [sizeErrorFiles, setSizeErrorFiles] = useState<{ name: string; sizeMB: number }[]>([]);
  const navigate = useNavigate();

  const onDrop = useCallback(async (acceptedFiles: File[]) => {
    const file = acceptedFiles[0];
    if (!file) return;

    setUploading(true);
    setError(null);
    setUploadProgress(0);

    try {
      const result = await uploadVideo(
        file,
        personName || '未知球員',
        dominantHand,
        (progress: number) => {
          setUploadProgress(progress);
        }
      );

      if (result.success) {
        navigate(`/analysis/${result.file_id}`);
      } else {
        setError(result.error || '上傳失敗');
      }
    } catch (err) {
      setError('上傳過程中發生錯誤');
    } finally {
      setUploading(false);
    }
  }, [navigate, personName, dominantHand]);

  const onDropRejected = useCallback((rejectedFiles: any[]) => {
    const oversized = rejectedFiles
      .filter(r => r.errors?.some((e: any) => e.code === 'file-too-large'))
      .map(r => ({ name: r.file.name, sizeMB: r.file.size / (1024 * 1024) }));
    if (oversized.length > 0) setSizeErrorFiles(oversized);
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    onDropRejected,
    accept: {
      'video/*': ['.mp4', '.avi', '.mov', '.mkv']
    },
    maxSize: MAX_SIZE_MB * 1024 * 1024,
    multiple: false
  });

  return (
    <div className="max-w-4xl mx-auto">
      <FileSizeErrorModal
        files={sizeErrorFiles}
        maxSizeMB={MAX_SIZE_MB}
        onClose={() => setSizeErrorFiles([])}
      />
      <div className="text-center mb-8">
        <h1 className="text-4xl font-bold text-gray-800 mb-4">
          上傳網球影片
        </h1>
        <p className="text-lg text-gray-600">
          支援 MP4、AVI、MOV、MKV 格式，檔案大小限制 500MB
        </p>
      </div>

      <div className="bg-white rounded-lg shadow-lg p-8">
        {/* 球員資訊 */}
        <div className="mb-6 space-y-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">
              球員姓名
            </label>
            <input
              type="text"
              value={personName}
              onChange={(e) => setPersonName(e.target.value)}
              placeholder="請輸入球員姓名"
              disabled={uploading}
              className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-blue-500 focus:border-blue-500 text-gray-900"
            />
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              慣用手
            </label>
            <div className="flex gap-6">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="radio"
                  value="right"
                  checked={dominantHand === 'right'}
                  onChange={() => setDominantHand('right')}
                  disabled={uploading}
                />
                <span className="text-gray-700">右手</span>
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="radio"
                  value="left"
                  checked={dominantHand === 'left'}
                  onChange={() => setDominantHand('left')}
                  disabled={uploading}
                />
                <span className="text-gray-700">左手</span>
              </label>
            </div>
          </div>
        </div>

        {!uploading ? (
          <div
            {...getRootProps()}
            className={`border-2 border-dashed rounded-lg p-12 text-center cursor-pointer transition-colors ${
              isDragActive
                ? 'border-blue-500 bg-blue-50'
                : 'border-gray-300 hover:border-blue-400 hover:bg-gray-50'
            }`}
          >
            <input {...getInputProps()} />
            <div className="text-6xl mb-4">📹</div>
            {isDragActive ? (
              <p className="text-xl text-blue-600">放開以上傳檔案...</p>
            ) : (
              <div>
                <p className="text-xl text-gray-600 mb-2">
                  拖拽影片檔案到此處，或點擊選擇檔案
                </p>
                <p className="text-sm text-gray-500">
                  支援的格式：MP4, AVI, MOV, MKV（最大 500MB）
                </p>
              </div>
            )}
          </div>
        ) : (
          <div className="text-center">
            <div className="text-6xl mb-4">⏳</div>
            <h3 className="text-xl font-semibold mb-4">正在上傳影片...</h3>
            <div className="w-full bg-gray-200 rounded-full h-4 mb-4">
              <div
                className="bg-blue-600 h-4 rounded-full transition-all duration-300"
                style={{ width: `${uploadProgress}%` }}
              ></div>
            </div>
            <p className="text-gray-600">{uploadProgress.toFixed(1)}% 完成</p>
          </div>
        )}

        {error && (
          <div className="mt-6 p-4 bg-red-50 border border-red-200 rounded-lg">
            <div className="flex">
              <div className="text-red-600 text-xl mr-3">❌</div>
              <div>
                <h4 className="text-red-800 font-semibold">上傳失敗</h4>
                <p className="text-red-600">{error}</p>
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="mt-8 bg-blue-50 rounded-lg p-6">
        <h2 className="text-xl font-semibold mb-4">📋 上傳注意事項</h2>
        <ul className="space-y-2 text-gray-700">
          <li className="flex items-start">
            <span className="text-blue-600 mr-2">•</span>
            建議使用高解析度影片以獲得更好的分析效果
          </li>
          <li className="flex items-start">
            <span className="text-blue-600 mr-2">•</span>
            確保影片中網球和球員清晰可見
          </li>
          <li className="flex items-start">
            <span className="text-blue-600 mr-2">•</span>
            影片長度建議在 30 秒到 5 分鐘之間
          </li>
          <li className="flex items-start">
            <span className="text-blue-600 mr-2">•</span>
            分析過程可能需要幾分鐘時間，請耐心等待
          </li>
        </ul>
      </div>
    </div>
  );
};

export default UploadPage;
