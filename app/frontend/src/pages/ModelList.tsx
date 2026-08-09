import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '@/api/client'
import type { ModelSummary } from '@/types'

export function ModelList() {
  const [models, setModels] = useState<ModelSummary[]>([])
  const [err, setErr] = useState('')

  useEffect(() => {
    api.listModels().then(setModels).catch(e => setErr(String(e)))
  }, [])

  return (
    <div className="mx-auto max-w-5xl">
      <div className="mb-6">
        <h1 className="text-2xl font-semibold text-slate-800">选择模型</h1>
        <p className="mt-1 text-sm text-slate-500">
          查看模型特征与返回示例，加载模型对探针参数批量预测老化良率。
        </p>
      </div>

      {err && (
        <div className="rounded-lg border border-warn/30 bg-warn/10 px-4 py-3 text-sm text-warn">
          加载失败: {err}
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2">
        {models.map(m => (
          <Link
            key={m.id}
            to={`/models/${m.id}`}
            className="group rounded-xl border border-slate-200 bg-white p-5 transition hover:border-brand-400 hover:shadow-md"
          >
            <div className="flex items-center justify-between">
              <div className="text-base font-semibold text-slate-800 group-hover:text-brand-700">
                {m.name}
              </div>
              <span className="rounded-full bg-brand-50 px-2 py-0.5 text-xs font-medium text-brand-700">
                {m.framework}
              </span>
            </div>
            <div className="mt-2 line-clamp-3 whitespace-pre-line text-sm text-slate-500">
              {m.description.trim()}
            </div>
            <div className="mt-3 text-xs text-slate-400">目标列 · {m.target}</div>
          </Link>
        ))}
      </div>
    </div>
  )
}
