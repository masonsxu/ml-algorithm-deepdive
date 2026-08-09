import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { Link, useParams } from 'react-router-dom'
import { api } from '@/api/client'
import type { ModelDetail } from '@/types'
import { ImportanceBar } from '@/components/charts'

export function ModelDetail() {
  const { id } = useParams<{ id: string }>()
  const [detail, setDetail] = useState<ModelDetail | null>(null)
  const [err, setErr] = useState('')

  useEffect(() => {
    if (!id) return
    setDetail(null)
    api
      .modelDetail(id)
      .then(setDetail)
      .catch(e => setErr(String(e)))
  }, [id])

  if (err) return <div className="text-warn">加载失败: {err}</div>
  if (!detail) return <div className="text-slate-400">加载中…</div>

  return (
    <div className="mx-auto max-w-5xl space-y-5">
      <div className="flex items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-semibold text-slate-800">{detail.name}</h1>
            <span className="rounded-full bg-brand-50 px-2 py-0.5 text-xs text-brand-700">
              {detail.framework}
            </span>
            <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs text-slate-500">
              二分类
            </span>
          </div>
          <p className="mt-1 whitespace-pre-line text-sm text-slate-500">
            {detail.description.trim()}
          </p>
        </div>
        <Link
          to={`/models/${detail.id}/predict`}
          className="shrink-0 rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700"
        >
          前往预测 →
        </Link>
      </div>

      <Section title="预测目标">
        <div className="grid gap-3 sm:grid-cols-3">
          <Field label="目标列" value={detail.target} />
          <Field label="特征总数" value={String(detail.feature_count)} />
          <Field label="输入列数" value={String(detail.input_columns.length)} />
        </div>
        <p className="mt-3 whitespace-pre-line text-sm text-slate-600">
          {detail.target_description.trim()}
        </p>
      </Section>

      <Section title="特征构成">
        <div className="grid gap-3 sm:grid-cols-3">
          {detail.feature_groups.map(g => (
            <div
              key={g.key}
              className="rounded-lg border border-slate-200 bg-slate-50 p-3"
            >
              <div className="flex items-center justify-between">
                <div className="text-sm font-medium text-slate-700">{g.name}</div>
                <div className="text-sm font-semibold text-brand-700">{g.count}</div>
              </div>
              <div className="mt-1 text-xs text-slate-500">{g.desc}</div>
            </div>
          ))}
        </div>
      </Section>

      {detail.importance_preview.length > 0 && (
        <Section title="特征重要性 Top 10（模型内置）">
          <ImportanceBar items={detail.importance_preview} />
        </Section>
      )}

      <Section title="输入列要求">
        <div className="flex flex-wrap items-center gap-1.5">
          {detail.input_columns.slice(0, 6).map(c => (
            <code
              key={c}
              className="rounded bg-slate-100 px-1.5 py-0.5 text-xs text-slate-700"
            >
              {c}
            </code>
          ))}
          <span className="text-xs text-slate-400">
            … 共 {detail.input_columns.length} 列（WaferID / X / Y + PROBE_TEST_*）
          </span>
        </div>
      </Section>

      {detail.output_example && (
        <Section title="返回示例">
          <pre className="overflow-auto rounded-lg bg-slate-900 p-4 text-xs leading-relaxed text-slate-100">
            {JSON.stringify(detail.output_example, null, 2)}
          </pre>
        </Section>
      )}

      {detail.notes && (
        <div className="whitespace-pre-line rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-800">
          {detail.notes.trim()}
        </div>
      )}
    </div>
  )
}

function Section({
  title,
  children,
}: {
  title: string
  children: ReactNode
}) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5">
      <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-400">
        {title}
      </h2>
      {children}
    </section>
  )
}

function Field({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2">
      <div className="text-xs text-slate-400">{label}</div>
      <div className="mt-0.5 text-sm font-medium text-slate-800">{value}</div>
    </div>
  )
}
