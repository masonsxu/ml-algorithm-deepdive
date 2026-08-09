import { useEffect, useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import { api } from '@/api/client'
import type { ModelSummary } from '@/types'

export function Layout() {
  const [models, setModels] = useState<ModelSummary[]>([])
  const [err, setErr] = useState('')

  useEffect(() => {
    api.listModels().then(setModels).catch(e => setErr(String(e)))
  }, [])

  return (
    <div className="flex h-screen flex-col">
      <header className="flex items-baseline gap-3 bg-slate-900 px-6 py-3 text-white">
        <div className="text-lg font-semibold">晶圆良率模型推理平台</div>
        <div className="text-xs text-slate-400">Wafer Yield · ML Inference</div>
      </header>
      <div className="flex min-h-0 flex-1">
        <aside className="w-60 shrink-0 overflow-y-auto border-r border-slate-200 bg-white p-3">
          <div className="mb-2 px-2 text-xs font-medium uppercase tracking-wide text-slate-400">
            模型
          </div>
          {err && <div className="px-2 text-xs text-warn">加载失败: {err}</div>}
          <nav className="space-y-1">
            {models.map(m => (
              <NavLink
                key={m.id}
                to={`/models/${m.id}`}
                className={({ isActive }) =>
                  `block rounded-md px-3 py-2 text-sm transition ${
                    isActive
                      ? 'bg-brand-50 text-brand-700'
                      : 'text-slate-600 hover:bg-slate-100'
                  }`
                }
              >
                <div className="font-medium">{m.name}</div>
                <div className="text-xs text-slate-400">{m.framework}</div>
              </NavLink>
            ))}
          </nav>
          <div className="mt-4 px-2 text-xs text-slate-400">
            平台从 <code className="text-slate-500">models/</code> 加载模型并复现
            notebook 特征工程后推理。
          </div>
        </aside>
        <main className="min-w-0 flex-1 overflow-auto p-6">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
