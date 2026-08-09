import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from '@/components/Layout'
import { ModelList } from '@/pages/ModelList'
import { ModelDetail } from '@/pages/ModelDetail'
import { Predict } from '@/pages/Predict'
import './index.css'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<ModelList />} />
          <Route path="models/:id" element={<ModelDetail />} />
          <Route path="models/:id/predict" element={<Predict />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  </StrictMode>,
)
