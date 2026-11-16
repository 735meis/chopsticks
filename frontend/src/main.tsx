import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { HashRouter, Routes, Route } from 'react-router-dom'
import './index.css'
import LandingPage from './LandingPage'
import App from './App'
import MissionLab from './MissionLab'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <HashRouter>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/demo" element={<App />} />
        <Route path="/lab" element={<MissionLab />} />
      </Routes>
    </HashRouter>
  </StrictMode>,
)
