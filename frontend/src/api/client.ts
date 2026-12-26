import type { AlgorithmResult, DemoMetadata, HealthInfo, SourceCodeResponse } from '../types/cv'

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const body = await res.json()
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail)
  }
  return (await res.json()) as T
}

export async function fetchHealth(): Promise<HealthInfo> {
  const res = await fetch('/api/health')
  return handleJson<HealthInfo>(res)
}

export async function fetchDemos(): Promise<DemoMetadata[]> {
  const res = await fetch('/api/demos')
  return handleJson<DemoMetadata[]>(res)
}

export async function fetchSourceCode(demoId: string): Promise<SourceCodeResponse> {
  const res = await fetch(`/api/source/${encodeURIComponent(demoId)}`)
  return handleJson<SourceCodeResponse>(res)
}

export interface RunDemoOptions {
  demoId: string
  params: Record<string, unknown>
  sampleId?: string | null
  file1?: File | null
  file2?: File | null
}

export async function runDemo({ demoId, params, sampleId, file1, file2 }: RunDemoOptions): Promise<AlgorithmResult> {
  const fd = new FormData()
  fd.append('params', JSON.stringify(params))
  if (sampleId) fd.append('sample_id', sampleId)
  if (file1) fd.append('image', file1)
  if (file2) fd.append('image2', file2)

  const res = await fetch(`/api/demos/${encodeURIComponent(demoId)}/run`, {
    method: 'POST',
    body: fd,
  })
  return handleJson<AlgorithmResult>(res)
}

export function buildWsUrl(path: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${window.location.host}${path}`
}
