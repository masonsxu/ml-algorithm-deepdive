import { useEffect, useRef } from 'react'
import { buildWaferMap } from '@wafertools/wafermap'
import { renderWaferMap } from '@wafertools/wafermap/render'
import type { WaferMapController } from '@wafertools/wafermap/render'
import { Plot } from '@/lib/plot'
import type { ImportanceItem, PredictRow, PredictSummary } from '@/types'

const COLOR = { base: '#4C78A8', spatial: '#2A9D8F', offset: '#E76F51', warn: '#E76F51' }
const CONFIG = { displayModeBar: false, responsive: true }

/** 预测概率分布直方图（按预测类别分色，叠加阈值竖线）。 */
export function ProbHistogram({
  rows,
  threshold,
}: {
  rows: PredictRow[]
  threshold: number
}) {
  const pass = rows.filter(r => r.pred === 1).map(r => r.proba)
  const fail = rows.filter(r => r.pred === 0).map(r => r.proba)
  const data = [
    {
      x: pass,
      type: 'histogram',
      name: `优品 pred=1（${pass.length}）`,
      opacity: 0.65,
      marker: { color: COLOR.spatial },
      nbinsx: 20,
    },
    {
      x: fail,
      type: 'histogram',
      name: `失效 pred=0（${fail.length}）`,
      opacity: 0.65,
      marker: { color: COLOR.warn },
      nbinsx: 20,
    },
  ]
  const layout = {
    barmode: 'overlay',
    xaxis: { title: '预测优品概率', range: [0, 1] },
    yaxis: { title: 'Die 数' },
    margin: { l: 44, r: 16, t: 8, b: 40 },
    height: 320,
    legend: { orientation: 'h', y: -0.28 } as const,
    shapes: [
      {
        type: 'line',
        x0: threshold,
        x1: threshold,
        y0: 0,
        y1: 1,
        yref: 'paper',
        line: { color: '#475569', dash: 'dash', width: 1 },
      },
    ],
  }
  return <Plot data={data} layout={layout} config={CONFIG} className="w-full" />
}

/**
 * 行业标准晶圆良率图（wafer bin map，@wafertools/wafermap）：
 * - 每个 die 一个方块，按 hard bin 着色（bin 1 = 优品 pass，bin 2 = 失效 fail）
 * - 自动推断 die pitch、晶圆直径、notch 与坐标原点
 * - 内置 toolbar：缩放、模式切换、图例、导出 PNG
 */
export function WaferMap({ rows }: { rows: PredictRow[] }) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const el = ref.current
    if (!el || rows.length === 0) return

    const dies = rows
      .filter(r => r.X != null && r.Y != null)
      .map(r => ({
        x: r.X as number,
        y: r.Y as number,
        hbin: r.pred === 1 ? 1 : 2,
      }))

    const result = buildWaferMap({
      results: dies,
      passBins: [1],
      dieConfig: { width: 1, height: 1 },
    })
    const controller: WaferMapController = renderWaferMap(el, result, {
      height: 480,
      passBins: [1],
    })
    return () => controller.destroy()
  }, [rows])

  if (rows.length === 0) {
    return (
      <div className="py-12 text-center text-sm text-slate-400">
        该范围无 Die 数据
      </div>
    )
  }
  return <div ref={ref} className="w-full" />
}

/** 特征重要性横条（按特征组着色）。 */
export function ImportanceBar({ items }: { items: ImportanceItem[] }) {
  const sorted = [...items].reverse()
  const data = [
    {
      type: 'bar',
      orientation: 'h',
      y: sorted.map(i => i.feature),
      x: sorted.map(i => i.importance),
      marker: {
        color: sorted.map(
          i => COLOR[i.group as keyof typeof COLOR] ?? '#94a3b8',
        ),
      },
      text: sorted.map(i => i.group),
      hovertemplate: '%{y}<br>重要性 %{x}（%{text}）<extra></extra>',
    },
  ]
  const layout = {
    xaxis: { title: '重要性' },
    margin: { l: 150, r: 16, t: 8, b: 40 },
    height: Math.max(320, items.length * 22 + 60),
  }
  return <Plot data={data} layout={layout} config={CONFIG} className="w-full" />
}

/** 优品 / 失效 占比环形图。 */
export function PassFailDonut({ summary }: { summary: PredictSummary }) {
  const total = summary.pred_pass + summary.pred_fail
  const data = [
    {
      type: 'pie',
      hole: 0.62,
      values: [summary.pred_pass, summary.pred_fail],
      labels: ['优品', '失效'],
      marker: { colors: [COLOR.spatial, COLOR.warn] },
      textinfo: 'percent',
      textfont: { color: '#fff' },
      hovertemplate: '%{label}: %{value}（%{percent}）<extra></extra>',
    },
  ]
  const layout = {
    margin: { l: 8, r: 8, t: 8, b: 8 },
    height: 260,
    annotations: [
      {
        text: `<b>${total}</b><br><span style="font-size:11px;color:#64748b">Die</span>`,
        showarrow: false,
        font: { size: 18 },
      },
    ],
    showlegend: true,
    legend: { orientation: 'h', y: -0.05 },
  }
  return <Plot data={data} layout={layout} config={CONFIG} className="w-full" />
}
