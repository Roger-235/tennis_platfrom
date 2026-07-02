import React from 'react';

interface RejectedFile {
  name: string;
  sizeMB: number;
}

interface FileSizeErrorModalProps {
  files: RejectedFile[];
  maxSizeMB: number;
  onClose: () => void;
}

const FileSizeErrorModal: React.FC<FileSizeErrorModalProps> = ({ files, maxSizeMB, onClose }) => {
  if (files.length === 0) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center"
      style={{ backgroundColor: 'rgba(0,0,0,0.5)' }}
      onClick={onClose}
    >
      <div
        className="bg-white rounded-2xl shadow-2xl p-8 max-w-md w-full mx-4"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center mb-4">
          <div className="w-12 h-12 bg-red-100 rounded-full flex items-center justify-center mr-4 flex-shrink-0">
            <svg className="w-6 h-6 text-red-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                d="M12 9v2m0 4h.01M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z" />
            </svg>
          </div>
          <div>
            <h3 className="text-lg font-bold text-gray-900">檔案過大</h3>
            <p className="text-sm text-gray-500">超過上限 {maxSizeMB} MB</p>
          </div>
        </div>

        <div className="bg-red-50 border border-red-200 rounded-lg p-4 mb-6">
          {files.map((f, i) => (
            <div key={i} className="flex items-center justify-between py-1">
              <span className="text-sm text-gray-800 truncate mr-4">{f.name}</span>
              <span className="text-sm font-semibold text-red-600 flex-shrink-0">
                {f.sizeMB.toFixed(1)} MB
              </span>
            </div>
          ))}
        </div>

        <p className="text-sm text-gray-600 mb-6">
          請壓縮影片或裁剪長度後再重新上傳，單個檔案大小需在 <strong>{maxSizeMB} MB</strong> 以內。
        </p>

        <button
          onClick={onClose}
          className="w-full py-3 bg-red-600 hover:bg-red-700 text-white font-semibold rounded-lg transition-colors"
        >
          我知道了
        </button>
      </div>
    </div>
  );
};

export default FileSizeErrorModal;
