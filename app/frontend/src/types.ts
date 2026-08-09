export interface ModelSummary {
  id: string
  name: string
  framework: string
  task: string
  target: string
  description: string
  notes: string
}

export interface FeatureGroup {
  key: string
  name: string
  count: number
  desc: string
}

export interface ImportanceItem {
  feature: string
  importance: number
  group: string
}

export interface ModelDetail extends ModelSummary {
  target_description: string
  feature_count: number
  feature_groups: FeatureGroup[]
  input_columns: string[]
  importance_preview: ImportanceItem[]
  output_example: Record<string, unknown> | null
}

export interface SampleInfo {
  name: string
  filename: string
  size: number
}

export interface PredictRow {
  WaferID: number | null
  X: number | null
  Y: number | null
  proba: number
  pred: number
}

export interface PredictSummary {
  pred_pass: number
  pred_fail: number
  mean_proba: number
  wafer_count: number
}

export interface PredictResponse {
  model_id: string
  target: string
  n: number
  threshold: number
  summary: PredictSummary
  wafer_ids: number[]
  importance: ImportanceItem[]
  rows: PredictRow[]
}
