// frontend/src/App.tsx

import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import Navbar from './components/Navbar'; // 假設 Navbar 在 src/components/
import HomePage from './pages/HomePage';
import UploadPage from './pages/UploadPage';
import AnalysisPage from './pages/AnalysisPage';
import ResultsPage from './pages/ResultsPage';
import MultiUploadPage from './pages/MultiUploadPage';
import MultiResultsPage from './pages/MultiResultsPage';
import PlayerDashboardPage from './pages/PlayerDashboardPage';
import PoseAugPage from './pages/PoseAugPage';
import './App.css';

function App() {
  return (
    <Router future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <div className="App min-h-screen bg-gray-50">
        <Navbar />
        <main className="container mx-auto px-4 py-8">
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/upload" element={<UploadPage />} />
            <Route path="/multiupload" element={<MultiUploadPage />} />
            
            {/* 🌟 新增：球員數據儀表板路由 🌟 */}
            <Route path="/dashboard" element={<PlayerDashboardPage />} />

            {/* PoseAug 姿態增強 */}
            <Route path="/poseaug" element={<PoseAugPage />} />

            {/* 單檔案分析/結果路由 */}
            <Route path="/analysis/:fileId" element={<AnalysisPage />} />
            <Route path="/results/:fileId" element={<ResultsPage />} />
            
            {/* 多檔案結果頁面 */}
            <Route path="/multi-results/:batchId" element={<MultiResultsPage />} />
          </Routes>
        </main>
      </div>
    </Router>
  );
}

export default App;