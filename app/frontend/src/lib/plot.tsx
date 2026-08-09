import createPlotlyComponent from 'react-plotly.js/factory'
import type { FC } from 'react'
import Plotly from 'plotly.js-dist-min'

// plotly.js-dist-min 无官方类型；factory 接受任意 Plotly 对象。
// 用宽松 props 类型规避 plotly.js 的类型摩擦。
export const Plot = createPlotlyComponent(Plotly) as unknown as FC<{
  data: unknown[]
  layout?: Record<string, unknown>
  config?: Record<string, unknown>
  className?: string
}>
