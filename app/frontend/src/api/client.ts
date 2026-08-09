import type {
  ModelDetail,
  ModelSummary,
  PredictResponse,
  SampleInfo,
} from '@/types'

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(path)
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`)
  return (await res.json()) as T
}

export const api = {
  listModels: () => getJson<ModelSummary[]>('/api/models'),
  modelDetail: (id: string) => getJson<ModelDetail>(`/api/models/${id}`),
  listSamples: () => getJson<SampleInfo[]>('/api/samples'),
  async predict(id: string, fd: FormData): Promise<PredictResponse> {
    const res = await fetch(`/api/models/${id}/predict`, {
      method: 'POST',
      body: fd,
    })
    if (!res.ok) throw new Error(`${res.status} ${await res.text()}`)
    return (await res.json()) as PredictResponse
  },
}
