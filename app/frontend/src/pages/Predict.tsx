import { useEffect, useMemo, useState } from 'react'
import type { ReactNode } from 'react'
import { Link, useParams } from 'react-router-dom'
import { api } from '@/api/client'
import type { ModelDetail, PredictResponse, SampleInfo } from '@/types'
import {
  ImportanceBar,
  PassFailDonut,
  ProbHistogram,
  WaferMap,
} from '@/components/charts'

export function Predict() {
  const { id } = useParams<{ id: string }>()
  const [detail, setDetail] = useState<ModelDetail | null>(null)
  const [samples, setSamples] = useState<SampleInfo[]>([])
  const [sampleName, setSampleName] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [threshold, setThreshold] = useState(0.5)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [err, setErr] = useState('')
  const [wafer, setWafer] = useState<number>(0)

  useEffect(() => {
    if (!id) return
    api
      .modelDetail(id)
      .then(setDetail)
      .catch(e => setErr(String(e)))
    api.listSamples().then(ss => {
      setSamples(ss)
      if (ss[0]) setSampleName(ss[0].name)
    })
  }, [id])

  async function run() {
    if (!id) return
    if (!sampleName && !file) {
      setErr('请选择内置示例或上传 CSV')
      return
    }
    setErr('')
    setLoading(true)
    setResult(null)
    try {
      const fd = new FormData()
      if (file) fd.append('file', file)
      else fd.append('sample', sampleName)
      fd.append('threshold', String(threshold))
      const res = await api.predict(id, fd)
      setResult(res)
      setWafer(pickDefaultWafer(res))
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading(false)
    }
  }

  const waferRows = useMemo(() => {
    if (!result) return []
    return result.rows.filter(r => r.WaferID === wafer)
  }, [result, wafer])

  return (
    <div className="mx-auto max-w-6xl space-y-5">
      <div>
        <Link
          to={`/models/${id}`}
          className="text-xs text-brand-600 hover:underline"
        >
          ← 返回模型信息
        </Link>
        <h1 className="mt-1 text-2xl font-semibold text-slate-800">
          {detail?.name ?? '…'} · 预测推理
        </h1>
      </div>

      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-400">
          输入
        </h2>
        <div className="grid gap-4 md:grid-cols-4">
          <div>
            <label className="mb-1 block text-xs text-slate-500">内置示例</label>
            <select
              value={sampleName}
              onChange={e => {
                setSampleName(e.target.value)
                setFile(null)
              }}
              className="w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 text-sm"
            >
              {samples.map(s => (
                <option key={s.name} value={s.name}>
                  {s.name}
                </option>
              ))}
            </select>
          </div>
          <div className="md:col-span-2">
            <label className="mb-1 block text-xs text-slate-500">
              或上传 CSV（含 WaferID / X / Y / PROBE_TEST_*）
            </label>
            <input
              type="file"
              accept=".csv"
              onChange={e => {
                const f = e.target.files?.[0] ?? null
                setFile(f)
                if (f) setSampleName('')
              }}
              className="block w-full text-sm text-slate-500 file:mr-3 file:rounded-md file:border-0 file:bg-brand-50 file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-brand-700 hover:file:bg-brand-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs text-slate-500">
              判定阈值 · {threshold.toFixed(2)}
            </label>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={threshold}
              onChange={e => setThreshold(Number(e.target.value))}
              className="w-full accent-brand-600"
            />
          </div>
        </div>
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <button
            onClick={run}
            disabled={loading || (!sampleName && !file)}
            className="rounded-lg bg-brand-600 px-5 py-2 text-sm font-medium text-white hover:bg-brand-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {loading ? '预测中…' : '运行预测'}
          </button>
          {file && (
            <span className="text-xs text-slate-500">已选文件: {file.name}</span>
          )}
          {err && <span className="text-xs text-warn">{err}</span>}
        </div>
      </section>

      {result && (
        <>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <Stat label="总 Die 数" value={result.n} />
            <Stat label="预测优品" value={result.summary.pred_pass} accent />
            <Stat label="预测失效" value={result.summary.pred_fail} warn />
            <Stat
              label="平均优品概率"
              value={result.summary.mean_proba.toFixed(4)}
            />
          </div>

          <div className="grid gap-5 lg:grid-cols-3">
            <Card title="优品 / 失效占比" className="lg:col-span-1">
              <PassFailDonut summary={result.summary} />
            </Card>
            <Card title="预测概率分布" className="lg:col-span-2">
              <ProbHistogram rows={result.rows} threshold={result.threshold} />
            </Card>
          </div>

          <Card title="特征重要性 Top 25">
            <ImportanceBar items={result.importance} />
          </Card>

          <Card title="晶圆良率图（按 Die 坐标着色）">
            <div className="mb-3 flex items-center gap-2 text-sm">
              <span className="text-slate-500">选择 Wafer:</span>
              <select
                value={wafer}
                onChange={e => setWafer(Number(e.target.value))}
                className="rounded-md border border-slate-300 px-2 py-1 text-sm"
              >
                {result.wafer_ids.map(w => {
                  const cnt = result.rows.filter(r => r.WaferID === w).length
                  return (
                    <option key={w} value={w}>
                      Wafer {w}（{cnt} Die）
                    </option>
                  )
                })}
              </select>
              <span className="text-xs text-slate-400">
                红色 = 低概率（失效），蓝色 = 高概率（优品）
              </span>
            </div>
            <WaferMap rows={waferRows} />
          </Card>

          <Card title={`逐 Die 结果（${result.rows.length} 行）`}>
            <div className="max-h-96 overflow-auto rounded-lg border border-slate-200">
              <table className="w-full text-sm">
                <thead className="sticky top-0 bg-slate-100 text-xs text-slate-500">
                  <tr>
                    <th className="px-3 py-2 text-left">WaferID</th>
                    <th className="px-3 py-2 text-left">X</th>
                    <th className="px-3 py-2 text-left">Y</th>
                    <th className="px-3 py-2 text-right">优品概率</th>
                    <th className="px-3 py-2 text-left">预测</th>
                  </tr>
                </thead>
                <tbody>
                  {result.rows.map((r, i) => (
                    <tr key={i} className="border-t border-slate-100">
                      <td className="px-3 py-1.5 text-slate-600">{r.WaferID}</td>
                      <td className="px-3 py-1.5 text-slate-600">{r.X}</td>
                      <td className="px-3 py-1.5 text-slate-600">{r.Y}</td>
                      <td className="px-3 py-1.5 text-right font-mono">
                        {r.proba.toFixed(4)}
                      </td>
                      <td className="px-3 py-1.5">
                        <span
                          className={`rounded-full px-2 py-0.5 text-xs ${
                            r.pred === 1
                              ? 'bg-emerald-50 text-emerald-700'
                              : 'bg-rose-50 text-rose-700'
                          }`}
                        >
                          {r.pred === 1 ? '优品' : '失效'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </div>
  )
}

function Stat({
  label,
  value,
  accent,
  warn,
}: {
  label: string
  value: number | string
  accent?: boolean
  warn?: boolean
}) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white px-4 py-3">
      <div className="text-xs text-slate-400">{label}</div>
      <div
        className={`mt-1 text-2xl font-semibold ${
          warn ? 'text-warn' : accent ? 'text-accent' : 'text-slate-800'
        }`}
      >
        {value}
      </div>
    </div>
  )
}

function Card({
  title,
  children,
  className = '',
}: {
  title: string
  children: ReactNode
  className?: string
}) {
  return (
    <section className={`rounded-xl border border-slate-200 bg-white p-5 ${className}`}>
      <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-400">
        {title}
      </h2>
      {children}
    </section>
  )
}

/** 选 die 数最多的 wafer 作为默认展示（行业标准：wafermap 为单片视图）。 */
function pickDefaultWafer(res: PredictResponse): number {
  let best = res.wafer_ids[0] ?? 0
  let maxDie = -1
  for (const w of res.wafer_ids) {
    const c = res.rows.filter(r => r.WaferID === w).length
    if (c > maxDie) {
      maxDie = c
      best = w
    }
  }
  return best
}
