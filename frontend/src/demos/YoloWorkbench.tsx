import React, { useCallback, useEffect, useRef, useState } from 'react'
import { Camera, CameraOff, Image as ImageIcon, Loader2, Play, SquareDashedMousePointer } from 'lucide-react'
import { buildWsUrl, runDemo } from '../api/client'
import { ImageUploader } from '../components/ImageUploader'
import { MetricsPanel } from '../components/MetricsPanel'
import { ParameterPanel } from '../components/ParameterPanel'
import { PipelineStrip } from '../components/PipelineStrip'
import type { AlgorithmResult, DemoMetadata, YoloDetection } from '../types/cv'

interface YoloWorkbenchProps {
  demo: DemoMetadata
}

export const YoloWorkbench: React.FC<YoloWorkbenchProps> = ({ demo }) => {
  const [mode, setMode] = useState<'static' | 'webcam'>('static')
  const [params, setParams] = useState<Record<string, unknown>>({
    conf_thresh: 0.35,
    iou_thresh: 0.45,
    roi_enabled: true,
  })
  const [roiBox, setRoiBox] = useState<[number, number, number, number]>([0.15, 0.14, 0.85, 0.86])
  const [sampleId, setSampleId] = useState<string | null>(demo.samples[0]?.id ?? null)
  const [file1, setFile1] = useState<File | null>(null)

  const [result, setResult] = useState<AlgorithmResult | null>(null)
  const [selectedStepId, setSelectedStepId] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // Webcam WebSocket live telemetry
  const videoRef = useRef<HTMLVideoElement>(null)
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null)
  const captureCanvasRef = useRef<HTMLCanvasElement>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const inFlightRef = useRef(false)
  const [wsConnected, setWsConnected] = useState(false)
  const [liveFps, setLiveFps] = useState(0)
  const [liveDetections, setLiveDetections] = useState<YoloDetection[]>([])
  const [liveRoiCount, setLiveRoiCount] = useState(0)
  const [liveTiming, setLiveTiming] = useState<{ infer_ms: number; total_ms: number } | null>(null)

  // ROI drag state on static or webcam canvas
  const dragStartRef = useRef<[number, number] | null>(null)

  const runStatic = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await runDemo({
        demoId: demo.id,
        params: { ...params, roi_box: roiBox },
        sampleId,
        file1,
      })
      setResult(res)
      setSelectedStepId((prev) => (prev && res.steps.some((s) => s.id === prev) ? prev : res.steps[res.steps.length - 1]?.id ?? null))
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setLoading(false)
    }
  }, [demo.id, params, roiBox, sampleId, file1])

  useEffect(() => {
    if (mode !== 'static') return
    const t = window.setTimeout(() => void runStatic(), 180)
    return () => window.clearTimeout(t)
  }, [mode, runStatic])

  const stopWebcam = useCallback(() => {
    wsRef.current?.close()
    wsRef.current = null
    streamRef.current?.getTracks().forEach((tr) => tr.stop())
    streamRef.current = null
    setWsConnected(false)
    inFlightRef.current = false
  }, [])

  // Push live config updates into active WebSocket
  useEffect(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(
        JSON.stringify({
          type: 'config',
          conf_thresh: params.conf_thresh,
          iou_thresh: params.iou_thresh,
          roi_enabled: params.roi_enabled,
          roi_box: roiBox,
        })
      )
    }
  }, [params, roiBox])

  const drawLiveOverlay = useCallback(
    (dets: YoloDetection[]) => {
      const canvas = overlayCanvasRef.current
      const video = videoRef.current
      if (!canvas || !video) return
      const w = video.videoWidth || 640
      const h = video.videoHeight || 480
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w
        canvas.height = h
      }
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.clearRect(0, 0, w, h)

      if (params.roi_enabled) {
        const [rx1, ry1, rx2, ry2] = roiBox
        ctx.fillStyle = 'rgba(34, 211, 238, 0.10)'
        ctx.fillRect(rx1 * w, ry1 * h, (rx2 - rx1) * w, (ry2 - ry1) * h)
        ctx.strokeStyle = '#22d3ee'
        ctx.lineWidth = 2
        ctx.setLineDash([6, 4])
        ctx.strokeRect(rx1 * w, ry1 * h, (rx2 - rx1) * w, (ry2 - ry1) * h)
        ctx.setLineDash([])
        ctx.fillStyle = '#22d3ee'
        ctx.font = '600 13px "JetBrains Mono", monospace'
        ctx.fillText(`ROI COUNT ZONE`, rx1 * w + 8, Math.max(18, ry1 * h + 18))
      }

      for (const d of dets) {
        const [x1, y1, x2, y2] = d.bbox_norm
        const px = x1 * w
        const py = y1 * h
        const pw = (x2 - x1) * w
        const ph = (y2 - y1) * h
        const color = !params.roi_enabled || d.in_roi ? '#34d399' : '#94a3b8'
        ctx.strokeStyle = color
        ctx.lineWidth = 2.5
        ctx.strokeRect(px, py, pw, ph)
        const tag = `${d.label} ${(d.confidence * 100).toFixed(0)}%`
        ctx.font = '600 12px "JetBrains Mono", monospace'
        const tw = ctx.measureText(tag).width + 10
        ctx.fillStyle = color
        ctx.fillRect(px, Math.max(0, py - 20), tw, 20)
        ctx.fillStyle = '#090d16'
        ctx.fillText(tag, px + 5, Math.max(14, py - 5))
      }
    },
    [params.roi_enabled, roiBox]
  )

  useEffect(() => {
    if (mode === 'webcam') drawLiveOverlay(liveDetections)
  }, [mode, liveDetections, drawLiveOverlay])

  useEffect(() => {
    if (mode !== 'webcam') {
      stopWebcam()
      return
    }
    let active = true
    let lastTs = performance.now()
    let rafTimer: number | null = null

    const start = async () => {
      setError(null)
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 } },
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

        const ws = new WebSocket(buildWsUrl('/ws/yolo'))
        wsRef.current = ws
        ws.onopen = () => {
          setWsConnected(true)
          ws.send(
            JSON.stringify({
              type: 'config',
              conf_thresh: params.conf_thresh,
              iou_thresh: params.iou_thresh,
              roi_enabled: params.roi_enabled,
              roi_box: roiBox,
            })
          )
        }
        ws.onmessage = (ev) => {
          inFlightRef.current = false
          const msg = JSON.parse(ev.data)
          if (msg.type === 'result') {
            const now = performance.now()
            const dt = Math.max(now - lastTs, 1)
            lastTs = now
            setLiveFps(Number((1000 / dt).toFixed(1)))
            setLiveDetections(msg.detections || [])
            setLiveRoiCount(msg.roi_count || 0)
            setLiveTiming(msg.timing || null)
          }
        }
        ws.onerror = () => setError('WebSocket 连接中断，请确认后端服务已运行。')
        ws.onclose = () => setWsConnected(false)

        const sendLoop = () => {
          if (!active) return
          const v = videoRef.current
          const cap = captureCanvasRef.current
          if (v && cap && ws.readyState === WebSocket.OPEN && !inFlightRef.current && v.readyState >= 2) {
            cap.width = 640
            cap.height = Math.round((v.videoHeight / Math.max(1, v.videoWidth)) * 640) || 480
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
                0.76
              )
            }
          }
          rafTimer = window.setTimeout(sendLoop, 70)
        }
        sendLoop()
      } catch (err) {
        setError(`无法打开摄像头：${err instanceof Error ? err.message : String(err)}（已保留静态样本检测模式）`)
      }
    }

    void start()
    return () => {
      active = false
      if (rafTimer !== null) window.clearTimeout(rafTimer)
      stopWebcam()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, stopWebcam])

  const handleRoiPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!params.roi_enabled) return
    const rect = e.currentTarget.getBoundingClientRect()
    const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
    const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height))
    dragStartRef.current = [nx, ny]
    e.currentTarget.setPointerCapture(e.pointerId)
  }

  const handleRoiPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragStartRef.current) return
    const rect = e.currentTarget.getBoundingClientRect()
    const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
    const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height))
    const [sx, sy] = dragStartRef.current
    setRoiBox([
      Number(Math.min(sx, nx).toFixed(3)),
      Number(Math.min(sy, ny).toFixed(3)),
      Number(Math.max(sx, nx).toFixed(3)),
      Number(Math.max(sy, ny).toFixed(3)),
    ])
  }

  const handleRoiPointerUp = () => {
    dragStartRef.current = null
  }

  const selectedStep = result?.steps.find((s) => s.id === selectedStepId)

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      <div className="lg:col-span-8 space-y-4">
        {/* Mode Switch Header */}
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
              单图白盒拆解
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
              摄像头实时检测 (WS)
            </button>
          </div>

          <div className="flex items-center gap-2 text-[11px] font-mono text-slate-400">
            <SquareDashedMousePointer className="w-3.5 h-3.5 text-cyan-400" />
            <span>可在画面上直接框选重画 ROI 计数区</span>
            {mode === 'static' && (
              <button
                type="button"
                onClick={() => void runStatic()}
                disabled={loading}
                className="ml-2 inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold"
              >
                {loading ? <Loader2 className="w-3 h-3 animate-spin" /> : <Play className="w-3 h-3" />}
                检测
              </button>
            )}
          </div>
        </div>

        {error && (
          <div className="rounded-xl bg-rose-950/50 border border-rose-500/45 px-4 py-3 text-xs text-rose-200">{error}</div>
        )}

        {/* Stage */}
        {mode === 'static' ? (
          <div
            className="relative rounded-xl bg-[#070b13] border border-slate-800/80 min-h-[420px] flex items-center justify-center overflow-hidden cursor-crosshair select-none"
            onPointerDown={handleRoiPointerDown}
            onPointerMove={handleRoiPointerMove}
            onPointerUp={handleRoiPointerUp}
          >
            {result ? (
              <img
                src={selectedStep ? selectedStep.image : result.output_image}
                alt="YOLO Detection Result"
                draggable={false}
                className="max-h-[520px] w-full object-contain pointer-events-none"
              />
            ) : (
              <div className="flex flex-col items-center gap-2 text-slate-400">
                <Loader2 className="w-6 h-6 animate-spin text-cyan-400" />
                <span className="text-xs font-mono">YOLOv8n ONNX 推理中...</span>
              </div>
            )}
          </div>
        ) : (
          <div
            className="relative rounded-xl bg-[#070b13] border border-slate-800/80 min-h-[420px] flex items-center justify-center overflow-hidden cursor-crosshair select-none"
            onPointerDown={handleRoiPointerDown}
            onPointerMove={handleRoiPointerMove}
            onPointerUp={handleRoiPointerUp}
          >
            <video ref={videoRef} playsInline muted className="max-h-[520px] w-full object-contain" />
            <canvas ref={overlayCanvasRef} className="absolute inset-0 w-full h-full object-contain pointer-events-none" />
            <canvas ref={captureCanvasRef} className="hidden" />
            <div className="absolute top-3 left-3 flex items-center gap-2 px-3 py-1 rounded-full bg-slate-950/85 border border-slate-700 text-[11px] font-mono">
              <span className={`w-2 h-2 rounded-full ${wsConnected ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'}`} />
              <span className="text-slate-200">{wsConnected ? 'WS STREAM LIVE' : 'CONNECTING...'}</span>
              <span className="text-cyan-300">{liveFps} FPS</span>
              {liveTiming && <span className="text-slate-400">Infer {liveTiming.infer_ms}ms</span>}
            </div>
            <div className="absolute top-3 right-3 px-3 py-1 rounded-lg bg-cyan-950/85 border border-cyan-500/40 text-xs font-mono text-cyan-200">
              ROI 计数: <strong className="text-base">{liveRoiCount}</strong> / 总计 {liveDetections.length}
            </div>
          </div>
        )}

        {mode === 'static' && result && (
          <PipelineStrip
            steps={result.steps}
            selectedStepId={selectedStepId}
            totalDurationMs={result.total_duration_ms}
            onSelectStep={(id) => setSelectedStepId(id)}
          />
        )}
      </div>

      {/* Right sidebar */}
      <div className="lg:col-span-4 space-y-4">
        {mode === 'static' && (
          <ImageUploader
            samples={demo.samples}
            selectedSampleId={sampleId}
            dualInput={false}
            customFile1Name={file1?.name}
            onSelectSample={(id) => {
              setSampleId(id)
              setFile1(null)
            }}
            onUploadFile1={(f) => setFile1(f)}
          />
        )}

        <ParameterPanel
          specs={demo.params}
          values={params}
          onChange={(k, v) => setParams((p) => ({ ...p, [k]: v }))}
          onReset={() => {
            setParams({ conf_thresh: 0.35, iou_thresh: 0.45, roi_enabled: true })
            setRoiBox([0.15, 0.14, 0.85, 0.86])
          }}
        />

        {mode === 'static' ? (
          <MetricsPanel result={result} />
        ) : (
          <div className="rounded-xl bg-[#0e1525] border border-slate-800/90 p-4 space-y-3">
            <div className="text-xs font-semibold text-slate-200 uppercase tracking-wider">实时检测遥测</div>
            <div className="grid grid-cols-2 gap-2 font-mono text-xs">
              <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-400">实时吞吐</div>
                <div className="text-cyan-300 font-bold mt-0.5">{liveFps} FPS</div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-400">ROI 区域计数</div>
                <div className="text-emerald-300 font-bold mt-0.5">{liveRoiCount} 个</div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-400">ONNX 推理耗时</div>
                <div className="text-slate-100 font-bold mt-0.5">{liveTiming?.infer_ms ?? 0} ms</div>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                <div className="text-[10px] text-slate-400">画面目标总数</div>
                <div className="text-slate-100 font-bold mt-0.5">{liveDetections.length} 个</div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
