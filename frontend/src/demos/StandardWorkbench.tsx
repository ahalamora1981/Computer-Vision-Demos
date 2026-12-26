import React, { useCallback, useEffect, useRef, useState } from 'react'
import { Crosshair, Download, Eye, Layers, Loader2, Play, SplitSquareHorizontal } from 'lucide-react'
import { runDemo } from '../api/client'
import { CompareSlider } from '../components/CompareSlider'
import { ImageUploader } from '../components/ImageUploader'
import { MetricsPanel } from '../components/MetricsPanel'
import { ParameterPanel } from '../components/ParameterPanel'
import { PipelineStrip } from '../components/PipelineStrip'
import type { AlgorithmResult, DemoMetadata } from '../types/cv'
import { CornerAdjustCanvas } from './CornerAdjustCanvas'

interface StandardWorkbenchProps {
  demo: DemoMetadata
}

export const StandardWorkbench: React.FC<StandardWorkbenchProps> = ({ demo }) => {
  const buildDefaults = useCallback(() => {
    const obj: Record<string, unknown> = {}
    for (const p of demo.params) obj[p.name] = p.default
    return obj
  }, [demo.params])

  const [params, setParams] = useState<Record<string, unknown>>(buildDefaults)
  const [sampleId, setSampleId] = useState<string | null>(demo.samples[0]?.id ?? null)
  const [file1, setFile1] = useState<File | null>(null)
  const [file2, setFile2] = useState<File | null>(null)
  const [manualCorners, setManualCorners] = useState<[number, number][] | null>(null)

  const [result, setResult] = useState<AlgorithmResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [viewMode, setViewMode] = useState<'compare' | 'step' | 'corners'>('compare')
  const [selectedStepId, setSelectedStepId] = useState<string | null>(null)

  // Reset state when switching demos
  useEffect(() => {
    setParams(buildDefaults())
    setSampleId(demo.samples[0]?.id ?? null)
    setFile1(null)
    setFile2(null)
    setManualCorners(null)
    setViewMode('compare')
    setSelectedStepId(null)
    setResult(null)
    setError(null)
  }, [demo.id, buildDefaults, demo.samples])

  const reqSeqRef = useRef(0)

  const execute = useCallback(
    async (overrideCorners?: [number, number][] | null) => {
      const seq = ++reqSeqRef.current
      setLoading(true)
      setError(null)
      try {
        const finalParams: Record<string, unknown> = { ...params }
        const cornersToUse = overrideCorners !== undefined ? overrideCorners : manualCorners
        if (demo.id === 'document-rectify' && cornersToUse) {
          finalParams.manual_corners = cornersToUse
        }
        const res = await runDemo({
          demoId: demo.id,
          params: finalParams,
          sampleId,
          file1,
          file2,
        })
        if (seq !== reqSeqRef.current) return
        setResult(res)
        setSelectedStepId((prev) => (prev && res.steps.some((s) => s.id === prev) ? prev : res.steps[res.steps.length - 1]?.id ?? null))
      } catch (err) {
        if (seq !== reqSeqRef.current) return
        setError(err instanceof Error ? err.message : String(err))
      } finally {
        if (seq === reqSeqRef.current) setLoading(false)
      }
    },
    [demo.id, params, sampleId, file1, file2, manualCorners]
  )

  // Debounced auto-run whenever sample/file/params change
  useEffect(() => {
    const timer = window.setTimeout(() => {
      void execute()
    }, 180)
    return () => window.clearTimeout(timer)
  }, [execute])

  const selectedStep = result?.steps.find((s) => s.id === selectedStepId) ?? result?.steps[result.steps.length - 1]
  const transparentPng = result?.extra?.transparent_png

  const handleDownload = (dataUri: string, suffix: string) => {
    const a = document.createElement('a')
    a.href = dataUri
    a.download = `visionlab_${demo.id}_${suffix}`
    a.click()
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      {/* Left main visual stage */}
      <div className="lg:col-span-8 space-y-4">
        {/* View mode toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-[#0e1525] border border-slate-800/90 px-3.5 py-2.5">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setViewMode('compare')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                viewMode === 'compare'
                  ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-500/40'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/70'
              }`}
            >
              <SplitSquareHorizontal className="w-3.5 h-3.5" />
              卷帘对比
            </button>

            <button
              type="button"
              onClick={() => setViewMode('step')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                viewMode === 'step'
                  ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-500/40'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/70'
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              白盒步骤检视
            </button>

            {demo.interactive_mode === 'corner_drag' && (
              <button
                type="button"
                onClick={() => setViewMode('corners')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  viewMode === 'corners'
                    ? 'bg-amber-500/20 text-amber-200 border border-amber-500/40'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/70'
                }`}
              >
                <Crosshair className="w-3.5 h-3.5" />
                拖拽微调 4 角点
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            {transparentPng && (
              <button
                type="button"
                onClick={() => handleDownload(transparentPng, 'transparent.png')}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-emerald-600/20 hover:bg-emerald-600/30 text-emerald-300 border border-emerald-500/40 transition-colors"
              >
                <Download className="w-3.5 h-3.5" />
                导出透明 PNG
              </button>
            )}
            {result?.output_image && (
              <button
                type="button"
                onClick={() => handleDownload(result.output_image, 'output.jpg')}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors"
              >
                <Download className="w-3.5 h-3.5" />
                保存结果图
              </button>
            )}
            <button
              type="button"
              onClick={() => void execute()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 text-slate-950 transition-colors disabled:opacity-60"
            >
              {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              重新计算
            </button>
          </div>
        </div>

        {/* Error banner */}
        {error && (
          <div className="rounded-xl bg-rose-950/50 border border-rose-500/45 px-4 py-3 text-xs text-rose-200">
            执行出错：{error}
          </div>
        )}

        {/* Main Canvas Viewport */}
        <div className="relative">
          {loading && !result && (
            <div className="min-h-[420px] rounded-xl bg-[#070b13] border border-slate-800 flex flex-col items-center justify-center gap-3 text-slate-400">
              <Loader2 className="w-7 h-7 animate-spin text-cyan-400" />
              <span className="text-xs font-mono">正在执行视觉算法流水线...</span>
            </div>
          )}

          {result && viewMode === 'compare' && (
            <CompareSlider
              beforeSrc={result.input_preview || result.output_image}
              afterSrc={result.output_image}
              beforeLabel={demo.dual_input ? 'INPUT · 参考/双图' : 'INPUT · 原始图像'}
              afterLabel={`OUTPUT · ${result.total_duration_ms.toFixed(1)} ms`}
            />
          )}

          {result && viewMode === 'step' && selectedStep && (
            <div className="rounded-xl bg-[#070b13] border border-slate-800/80 overflow-hidden">
              <div className="px-4 py-2.5 bg-slate-900/70 border-b border-slate-800 flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs font-medium text-cyan-200">
                  <Eye className="w-3.5 h-3.5" />
                  <span>{selectedStep.title}</span>
                </div>
                <span className="font-mono text-[11px] text-slate-400">{selectedStep.duration_ms.toFixed(1)} ms</span>
              </div>
              <div className="p-3 flex items-center justify-center min-h-[380px]">
                <img
                  src={selectedStep.image}
                  alt={selectedStep.title}
                  className="max-h-[500px] w-full object-contain rounded"
                />
              </div>
              <div className="px-4 py-2.5 bg-slate-900/50 border-t border-slate-800 text-xs text-slate-300">
                {selectedStep.description}
              </div>
            </div>
          )}

          {result && viewMode === 'corners' && demo.interactive_mode === 'corner_drag' && (
            <CornerAdjustCanvas
              imageSrc={result.input_preview || result.output_image}
              corners={manualCorners ?? result.extra?.corners ?? [[0.15, 0.15], [0.85, 0.15], [0.85, 0.85], [0.15, 0.85]]}
              onCornersCommit={(pts) => {
                setManualCorners(pts)
                void execute(pts)
              }}
              onResetAuto={() => {
                setManualCorners(null)
                void execute(null)
              }}
            />
          )}

          {loading && result && (
            <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20 inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-slate-950/90 border border-cyan-500/40 text-xs font-mono text-cyan-300 shadow-lg">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              重算中...
            </div>
          )}
        </div>

        {/* Summary bar */}
        {result && (
          <div className="rounded-xl bg-[#0e1525] border border-slate-800/80 px-4 py-2.5 text-xs text-slate-300 flex items-center justify-between gap-3">
            <span>{result.summary}</span>
            <span className="font-mono text-[11px] text-slate-400 shrink-0">
              {result.steps.length} 阶段 · {result.total_duration_ms.toFixed(1)} ms
            </span>
          </div>
        )}

        {/* White-box pipeline filmstrip */}
        {result && (
          <PipelineStrip
            steps={result.steps}
            selectedStepId={selectedStepId}
            totalDurationMs={result.total_duration_ms}
            onSelectStep={(id) => {
              setSelectedStepId(id)
              setViewMode('step')
            }}
          />
        )}
      </div>

      {/* Right inspector column */}
      <div className="lg:col-span-4 space-y-4">
        <ImageUploader
          samples={demo.samples}
          selectedSampleId={sampleId}
          dualInput={demo.dual_input}
          customFile1Name={file1?.name}
          customFile2Name={file2?.name}
          onSelectSample={(id) => {
            setSampleId(id)
            setFile1(null)
            setFile2(null)
            setManualCorners(null)
          }}
          onUploadFile1={(f) => {
            setFile1(f)
            setManualCorners(null)
          }}
          onUploadFile2={
            demo.dual_input
              ? (f) => {
                  setFile2(f)
                }
              : undefined
          }
        />

        <ParameterPanel
          specs={demo.params}
          values={params}
          onChange={(name, val) => setParams((prev) => ({ ...prev, [name]: val }))}
          onReset={() => {
            setParams(buildDefaults())
            setManualCorners(null)
          }}
        />

        <MetricsPanel result={result} />
      </div>
    </div>
  )
}
