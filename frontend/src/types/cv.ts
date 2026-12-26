export type VerdictLevel = 'info' | 'success' | 'warning' | 'danger'

export interface MetricItem {
  key: string
  label: string
  value: string
  unit: string
  highlight: 'default' | VerdictLevel
}

export interface VerdictInfo {
  label: string
  level: VerdictLevel
  score?: number | null
  detail: string
}

export interface StepResult {
  id: string
  title: string
  description: string
  duration_ms: number
  image: string
  meta: Record<string, unknown>
}

export interface YoloDetection {
  class_id: number
  label: string
  confidence: number
  bbox: [number, number, number, number]
  bbox_norm: [number, number, number, number]
  in_roi: boolean
}

export interface DefectItem {
  id: string
  kind: string
  area_px: number
  bbox: [number, number, number, number]
  center: [number, number]
}

export interface AlgorithmResult {
  demo_id: string
  status: 'ok' | 'warning' | 'error'
  summary: string
  verdict?: VerdictInfo | null
  metrics: MetricItem[]
  extra: {
    corners?: [number, number][]
    homography_matrix?: number[][]
    defects?: DefectItem[]
    histograms?: { before: number[]; after: number[] }
    detections?: YoloDetection[]
    class_counts?: Record<string, number>
    timing?: { preprocess_ms: number; infer_ms: number; nms_ms: number; total_ms: number }
    roi_box?: [number, number, number, number] | null
    transparent_png?: string
    [key: string]: unknown
  }
  output_image: string
  input_preview?: string | null
  steps: StepResult[]
  total_duration_ms: number
  warnings: string[]
}

export interface ParamOption {
  value: string
  label: string
}

export interface ParamSpec {
  name: string
  label: string
  type: 'slider' | 'select' | 'toggle'
  default: string | number | boolean
  min?: number | null
  max?: number | null
  step?: number | null
  options: ParamOption[]
  description: string
}

export interface SampleItem {
  id: string
  label: string
  description: string
  image_url: string
  image2_url?: string | null
  filename: string
  filename2?: string | null
}

export interface DemoMetadata {
  id: string
  title: string
  subtitle: string
  category: 'geometry' | 'forensics' | 'deep_learning'
  category_label: string
  runtime: 'backend_rest' | 'backend_ws' | 'browser_wasm'
  runtime_badge: string
  description: string
  tags: string[]
  dual_input: boolean
  supports_webcam: boolean
  interactive_mode?: string | null
  thumbnail_url: string
  samples: SampleItem[]
  params: ParamSpec[]
}

export interface SourceCodeResponse {
  demo_id: string
  filename: string
  relative_path: string
  language: string
  line_count: number
  code: string
  math_notes: string
}

export interface HealthInfo {
  status: string
  python_version: string
  opencv_version: string
  onnxruntime_version: string
  onnx_providers: string[]
  cpu_count: number
  models: Record<string, { ready: boolean; size_mb: number }>
  demo_count: number
}
