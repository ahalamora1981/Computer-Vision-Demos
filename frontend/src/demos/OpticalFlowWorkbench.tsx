import React, { useCallback, useEffect, useRef, useState } from 'react'
import { Camera, CameraOff, Image as ImageIcon, Loader2, Play } from 'lucide-react'
import { buildWsUrl, runDemo } from '../api/client'
import { ImageUploader } from '../components/ImageUploader'
import { MetricsPanel } from '../components/MetricsPanel'
import { ParameterPanel } from '../components/ParameterPanel'
import { PipelineStrip } from '../components/PipelineStrip'
import type { AlgorithmResult, DemoMetadata } from '../types/cv'

interface OpticalFlowWorkbenchProps {
  demo: DemoMetadata
}

export const OpticalFlowWorkbench: React.FC<OpticalFlowWorkbenchProps> = ({ demo }) => {
  const [mode, setMode] = useState<'static' | 'webcam'>('static')
  const [params, setParams] = useState<Record<string, unknown>>({
    mode: 'dense_hsv',
    winsize: 15,
    motion_gain: 3.5,
  })
  const [sampleId, setSampleId] = useState<string | null>(demo.samples[0]?.id ?? null)
  const [file1, setFile1] = useState<File | null>(null)
  const [file2, setFile2] = useState<File | null>(null)

  const [result, setResult] = useState<AlgorithmResult | null>(null)
  const [selectedStepId, setSelectedStepId] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // Live WebSocket flow
  const videoRef = useRef<HTMLVideoElement>(null)
  const captureCanvasRef = useRef<HTMLCanvasElement>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const inFlightRef = useRef(false)
  const [liveFrameSrc, setLiveFrameSrc] = useState<string | null>(null)
  const [liveMetrics, setLiveMetrics] = useState<{
    mean_magnitude: number
    active_ratio: number
    dominant_angle: number
    tracked_points: number
  } | null>(null)
  const [liveMs, setLiveMs] = useState(0)

  const runStatic = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await runDemo({ demoId: demo.id, params, sampleId, file1, file2 })
      setResult(res)
      setSelectedStepId((prev) => (prev && res.steps.some((s) => s.id === prev) ? prev : res.steps[1]?.id ?? res.steps[0]?.id ?? null))
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setLoading(false)
    }
  }, [demo.id, params, sampleId, file1, file2])

  useEffect(() => {
    if (mode !== 'static') return
    const t = window.setTimeout(() => void runStatic(), 180)
    return () => window.clearTimeout(t)
  }, [mode, runStatic])

  useEffect(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'config', ...params }))
    }
  }, [params])

  useEffect(() => {
    if (mode !== 'webcam') return
    let active = true
    let timer: number | null = null

    const start = async () => {
      setError(null)
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 480 }, height: { ideal: 360 } },
          audio: false,
        })
        if (!active) {
          stream.getTracks().forEach((t) => t.stop())
          return
        }
        streamRef.current = stream
        if (videoRef.current) {
          videoRef.current.srcObject = stream
          await videoRef.current.play()
        }

        const ws = new WebSocket(buildWsUrl('/ws/optical-flow'))
        wsRef.current = ws
        ws.onopen = () => ws.send(JSON.stringify({ type: 'config', ...params }))
        ws.onmessage = (ev) => {
          inFlightRef.current = false
          const msg = JSON.parse(ev.data)
          if (msg.type === 'result') {
            setLiveFrameSrc(msg.image)
            setLiveMetrics(msg.metrics)
            setLiveMs(msg.duration_ms ?? 0)
          }
        }
        ws.onerror = () => setError('光流 WebSocket 连接中断。')

        const pump = () => {
          if (!active) return
          const v = videoRef.current
          const cap = captureCanvasRef.current
          if (v && cap && ws.readyState === WebSocket.OPEN && !inFlightRef.current && v.readyState >= 2) {
            cap.width = 480
            cap.height = Math.round((v.videoHeight / Math.max(1, v.videoWidth)) * 480) || 360
            const cctx = cap.getContext('2d')
            if (cctx) {
              cctx.drawImage(v, 0, 0, cap.width, cap.height)
              inFlightRef.current = true
              cap.toBlob(
                (blob) => {
                  if (blob && ws.readyState === WebSocket.OPEN) ws.send(blob)
                  else inFlightRef.current = false
                },
                'image/jpeg',
                0.72
              )
            }
          }
          timer = window.setTimeout(pump, 75)
        }
        pump()
      } catch (err) {
        setError(`无法打开摄像头：${err instanceof Error ? err.message : String(err)}`)
      }
    }

    void start()
    return () => {
      active = false
      if (timer !== null) window.clearTimeout(timer)
      wsRef.current?.close()
      wsRef.current = null
      streamRef.current?.getTracks().forEach((t) => t.stop())
      streamRef.current = null
      inFlightRef.current = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode])

  const selectedStep = result?.steps.find((s) => s.id === selectedStepId)

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      <div className="lg:col-span-8 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-[#0e1525] border border-slate-800/90 px-3.5 py-2.5">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setMode('static')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ${
                mode === 'static'
                  ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-500/40'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
              }`}
            >
              <ImageIcon className="w-3.5 h-3.5" />
              双帧运动白盒分析
            </button>
            <button
              type="button"
              onClick={() => setMode('webcam')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ${
                mode === 'webcam'
                  ? 'bg-emerald-500/20 text-emerald-200 border border-emerald-500/40'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
              }`}
            >
              {mode === 'webcam' ? <CameraOff className="w-3.5 h-3.5" /> : <Camera className="w-3.5 h-3.5" />}
              摄像头实时光流 (WS)
            </button>
          </div>
          {mode === 'static' && (
            <button
              type="button"
              onClick={() => void runStatic()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 text-slate-950"
            >
              {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              重算光流
            </button>
          )}
        </div>

        {error && (
          <div className="rounded-xl bg-rose-950/50 border border-rose-500/45 px-4 py-3 text-xs text-rose-200">{error}</div>
        )}

        <div className="relative rounded-xl bg-[#070b13] border border-slate-800/80 min-h-[420px] flex items-center justify-center overflow-hidden">
          <video ref={videoRef} playsInline muted className="hidden" />
          <canvas ref={captureCanvasRef} className="hidden" />

          {mode === 'static' ? (
            result ? (
              <img
                src={selectedStep ? selectedStep.image : result.output_image}
                alt="Optical Flow Output"
                className="max-h-[520px] w-full object-contain"
              />
            ) : (
              <Loader2 className="w-7 h-7 animate-spin text-cyan-400" />
            )
          ) : liveFrameSrc ? (
            <>
              <img src={liveFrameSrc} alt="Live Optical Flow" className="max-h-[520px] w-full object-contain" />
              <div className="absolute top-3 left-3 px-3 py-1 rounded-full bg-slate-950/85 border border-slate-700 text-[11px] font-mono text-cyan-300">
                LIVE OPTICAL FLOW · {liveMs} ms/frame
              </div>
            </>
          ) : (
            <div className="flex flex-col items-center gap-2 text-slate-400 text-xs font-mono">
              <Loader2 className="w-6 h-6 animate-spin text-cyan-400" />
              等待摄像头运动帧...
            </div>
          )}
        </div>

        {mode === 'static' && result && (
          <PipelineStrip
            steps={result.steps}
            selectedStepId={selectedStepId}
            totalDurationMs={result.total_duration_ms}
            onSelectStep={(id) => setSelectedStepId(id)}
          />
        )}
      </div>

      <div className="lg:col-span-4 space-y-4">
        {mode === 'static' && (
          <ImageUploader
            samples={demo.samples}
            selectedSampleId={sampleId}
            dualInput
            customFile1Name={file1?.name}
            customFile2Name={file2?.name}
            onSelectSample={(id) => {
              setSampleId(id)
              setFile1(null)
              setFile2(null)
            }}
            onUploadFile1={(f) => setFile1(f)}
            onUploadFile2={(f) => setFile2(f)}
          />
        )}

        <ParameterPanel
          specs={demo.params}
          values={params}
          onChange={(k, v) => setParams((p) => ({ ...p, [k]: v }))}
          onReset={() => setParams({ mode: 'dense_hsv', winsize: 15, motion_gain: 3.5 })}
        />

        {mode === 'static' ? (
          <MetricsPanel result={result} />
        ) : (
          <div className="rounded-xl bg-[#0e1525] border border-slate-800/90 p-4 space-y-2.5">
            <div className="text-xs font-semibold text-slate-200 uppercase tracking-wider">实时运动场统计</div>
            <div className="grid grid-cols-2 gap-2 font-mono text-xs">
              <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-400">平均运动幅值</div>
                <div className="text-cyan-300 font-bold">{liveMetrics?.mean_magnitude ?? 0} px</div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-400">活跃运动占比</div>
                <div className="text-emerald-300 font-bold">{liveMetrics?.active_ratio ?? 0}%</div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-400">主运动方向</div>
                <div className="text-slate-100 font-bold">{liveMetrics?.dominant_angle ?? 0}°</div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-400">帧处理延迟</div>
                <div className="text-slate-100 font-bold">{liveMs} ms</div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
