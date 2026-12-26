import React, { useCallback, useEffect, useRef, useState } from 'react'
import { FaceLandmarker, FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision'
import { Camera, CameraOff, Hand, Image as ImageIcon, Loader2, ScanFace, Upload } from 'lucide-react'
import {
  HAND_CONNECTIONS,
  classifyHandGesture,
  computeFaceBiometrics,
  drawHeadPoseAxes,
  type HandGestureMetrics,
  type HeadPoseMetrics,
  type Point3D,
} from '../algorithms/faceHandEngine'
import type { DemoMetadata } from '../types/cv'

interface FaceHandWorkbenchProps {
  demo: DemoMetadata
}

const WASM_ROOT = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
const FACE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'

export const FaceHandWorkbench: React.FC<FaceHandWorkbenchProps> = ({ demo }) => {
  const [taskMode, setTaskMode] = useState<'face' | 'hand'>('face')
  const [sourceMode, setSourceMode] = useState<'static' | 'webcam'>('static')
  const [modelLoading, setModelLoading] = useState(false)
  const [modelReady, setModelReady] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [fps, setFps] = useState(0)

  const [faceMetrics, setFaceMetrics] = useState<HeadPoseMetrics | null>(null)
  const [blinkCount, setBlinkCount] = useState(0)
  const wasBlinkingRef = useRef(false)
  const [handMetrics, setHandMetrics] = useState<HandGestureMetrics[]>([])

  const [staticImgUrl, setStaticImgUrl] = useState<string>(demo.samples[0]?.image_url ?? '')
  const fileInputRef = useRef<HTMLInputElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const rafRef = useRef<number | null>(null)

  const faceLandmarkerRef = useRef<FaceLandmarker | null>(null)
  const handLandmarkerRef = useRef<HandLandmarker | null>(null)

  const ensureLandmarker = useCallback(
    async (task: 'face' | 'hand', runMode: 'IMAGE' | 'VIDEO') => {
      setModelLoading(true)
      setError(null)
      try {
        const vision = await FilesetResolver.forVisionTasks(WASM_ROOT)
        if (task === 'face') {
          if (faceLandmarkerRef.current) {
            await faceLandmarkerRef.current.setOptions({ runningMode: runMode })
          } else {
            faceLandmarkerRef.current = await FaceLandmarker.createFromOptions(vision, {
              baseOptions: { modelAssetPath: FACE_MODEL_URL },
              outputFacialTransformationMatrixes: true,
              minFaceDetectionConfidence: 0.25,
              minFacePresenceConfidence: 0.25,
              runningMode: runMode,
              numFaces: 2,
            })
          }
          setModelReady(`FaceLandmarker 468pt (${runMode})`)
        } else {
          if (handLandmarkerRef.current) {
            await handLandmarkerRef.current.setOptions({ runningMode: runMode })
          } else {
            handLandmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
              baseOptions: { modelAssetPath: HAND_MODEL_URL },
              minHandDetectionConfidence: 0.25,
              minHandPresenceConfidence: 0.25,
              runningMode: runMode,
              numHands: 2,
            })
          }
          setModelReady(`HandLandmarker 21pt (${runMode})`)
        }
      } catch (err) {
        setError(`MediaPipe WASM 初始化失败：${err instanceof Error ? err.message : String(err)}`)
        throw err
      } finally {
        setModelLoading(false)
      }
    },
    []
  )

  const renderFaceResult = useCallback(
    (
      ctx: CanvasRenderingContext2D,
      w: number,
      h: number,
      landmarksList: Point3D[][],
      matrices?: { data: number[] }[]
    ) => {
      if (!landmarksList.length) {
        setFaceMetrics(null)
        return
      }
      landmarksList.forEach((pts, idx) => {
        // Draw 468 mesh points
        ctx.fillStyle = idx === 0 ? 'rgba(34, 211, 238, 0.78)' : 'rgba(52, 211, 153, 0.72)'
        for (let i = 0; i < pts.length; i++) {
          ctx.fillRect(pts[i].x * w - 1, pts[i].y * h - 1, 2, 2)
        }
        // Highlight eye contours & lips
        const keyIndices = [33, 133, 159, 145, 362, 263, 386, 374, 13, 14, 78, 308]
        ctx.fillStyle = '#fbbf24'
        for (const k of keyIndices) {
          ctx.beginPath()
          ctx.arc(pts[k].x * w, pts[k].y * h, 2.5, 0, Math.PI * 2)
          ctx.fill()
        }

        const mat = matrices?.[idx]?.data
        const bio = computeFaceBiometrics(pts, mat)
        if (idx === 0) {
          setFaceMetrics(bio)
          if (bio.isBlinking && !wasBlinkingRef.current) {
            setBlinkCount((c) => c + 1)
          }
          wasBlinkingRef.current = bio.isBlinking
        }
        drawHeadPoseAxes(ctx, pts[1], w, h, bio)
      })
    },
    []
  )

  const renderHandResult = useCallback(
    (
      ctx: CanvasRenderingContext2D,
      w: number,
      h: number,
      hands: Point3D[][],
      handedness: { categoryName: string }[][]
    ) => {
      const summaries: HandGestureMetrics[] = []
      hands.forEach((pts, idx) => {
        const side = handedness?.[idx]?.[0]?.categoryName ?? `Hand ${idx + 1}`
        const info = classifyHandGesture(pts, side)
        summaries.push(info)

        ctx.strokeStyle = idx === 0 ? '#22d3ee' : '#a78bfa'
        ctx.lineWidth = 2.5
        for (const [a, b] of HAND_CONNECTIONS) {
          ctx.beginPath()
          ctx.moveTo(pts[a].x * w, pts[a].y * h)
          ctx.lineTo(pts[b].x * w, pts[b].y * h)
          ctx.stroke()
        }

        pts.forEach((p, j) => {
          const isTip = [4, 8, 12, 16, 20].includes(j)
          ctx.beginPath()
          ctx.arc(p.x * w, p.y * h, isTip ? 5 : 3, 0, Math.PI * 2)
          ctx.fillStyle = isTip ? '#34d399' : '#f8fafc'
          ctx.fill()
        })

        // Floating gesture badge near wrist
        const wx = pts[0].x * w
        const wy = Math.max(24, pts[0].y * h - 18)
        ctx.fillStyle = 'rgba(9, 13, 22, 0.85)'
        ctx.fillRect(wx - 48, wy - 18, 126, 24)
        ctx.strokeStyle = '#22d3ee'
        ctx.lineWidth = 1
        ctx.strokeRect(wx - 48, wy - 18, 126, 24)
        ctx.fillStyle = '#67e8f9'
        ctx.font = '600 12px "Inter", sans-serif'
        ctx.fillText(`${side}: ${info.gestureZh}`, wx - 42, wy - 2)
      })
      setHandMetrics(summaries)
    },
    []
  )

  // Static image inference effect
  useEffect(() => {
    if (sourceMode !== 'static' || !staticImgUrl) return
    let cancelled = false

    const runOnStatic = async () => {
      try {
        await ensureLandmarker(taskMode, 'IMAGE')
        if (cancelled) return

        const img = new Image()
        img.crossOrigin = 'anonymous'
        img.src = staticImgUrl
        await new Promise<void>((resolve, reject) => {
          img.onload = () => resolve()
          img.onerror = () => reject(new Error('无法加载参考图片'))
        })
        if (cancelled) return

        const canvas = canvasRef.current
        if (!canvas) return
        canvas.width = img.naturalWidth
        canvas.height = img.naturalHeight
        const ctx = canvas.getContext('2d')
        if (!ctx) return
        ctx.drawImage(img, 0, 0)

        const t0 = performance.now()
        if (taskMode === 'face' && faceLandmarkerRef.current) {
          const res = faceLandmarkerRef.current.detect(canvas)
          renderFaceResult(
            ctx,
            canvas.width,
            canvas.height,
            res.faceLandmarks as unknown as Point3D[][],
            res.facialTransformationMatrixes as unknown as { data: number[] }[]
          )
        } else if (taskMode === 'hand' && handLandmarkerRef.current) {
          const res = handLandmarkerRef.current.detect(canvas)
          renderHandResult(
            ctx,
            canvas.width,
            canvas.height,
            res.landmarks as unknown as Point3D[][],
            res.handednesses as unknown as { categoryName: string }[][]
          )
        }
        const dt = Math.max(1, performance.now() - t0)
        setFps(Number((1000 / dt).toFixed(1)))
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err))
      }
    }

    void runOnStatic()
    return () => {
      cancelled = true
    }
  }, [sourceMode, taskMode, staticImgUrl, ensureLandmarker, renderFaceResult, renderHandResult])

  // Real-time 60fps Webcam loop
  useEffect(() => {
    if (sourceMode !== 'webcam') return
    let active = true
    let lastTime = performance.now()

    const startWebcam = async () => {
      try {
        await ensureLandmarker(taskMode, 'VIDEO')
        if (!active) return
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 960 }, height: { ideal: 540 } },
          audio: false,
        })
        if (!active) {
          stream.getTracks().forEach((t) => t.stop())
          return
        }
        streamRef.current = stream
        const video = videoRef.current
        if (!video) return
        video.srcObject = stream
        await video.play()

        const tick = () => {
          if (!active) return
          const canvas = canvasRef.current
          if (video.readyState >= 2 && canvas) {
            if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
              canvas.width = video.videoWidth
              canvas.height = video.videoHeight
            }
            const ctx = canvas.getContext('2d')
            if (ctx) {
              ctx.save()
              ctx.scale(-1, 1)
              ctx.drawImage(video, -canvas.width, 0, canvas.width, canvas.height)
              ctx.restore()

              const now = performance.now()
              if (taskMode === 'face' && faceLandmarkerRef.current) {
                const res = faceLandmarkerRef.current.detectForVideo(canvas, now)
                renderFaceResult(
                  ctx,
                  canvas.width,
                  canvas.height,
                  res.faceLandmarks as unknown as Point3D[][],
                  res.facialTransformationMatrixes as unknown as { data: number[] }[]
                )
              } else if (taskMode === 'hand' && handLandmarkerRef.current) {
                const res = handLandmarkerRef.current.detectForVideo(canvas, now)
                renderHandResult(
                  ctx,
                  canvas.width,
                  canvas.height,
                  res.landmarks as unknown as Point3D[][],
                  res.handednesses as unknown as { categoryName: string }[][]
                )
              }

              const dt = Math.max(now - lastTime, 1)
              lastTime = now
              setFps(Number((1000 / dt).toFixed(1)))
            }
          }
          rafRef.current = requestAnimationFrame(tick)
        }
        rafRef.current = requestAnimationFrame(tick)
      } catch (err) {
        if (active) setError(`摄像头启动失败：${err instanceof Error ? err.message : String(err)}`)
      }
    }

    void startWebcam()
    return () => {
      active = false
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current)
      streamRef.current?.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
  }, [sourceMode, taskMode, ensureLandmarker, renderFaceResult, renderHandResult])

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      <div className="lg:col-span-8 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-[#0e1525] border border-slate-800/90 px-3.5 py-2.5">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setTaskMode('face')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ${
                taskMode === 'face'
                  ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-500/40'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
              }`}
            >
              <ScanFace className="w-3.5 h-3.5" />
              468点人脸网格 & 3D姿态
            </button>
            <button
              type="button"
              onClick={() => setTaskMode('hand')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ${
                taskMode === 'hand'
                  ? 'bg-violet-500/20 text-violet-200 border border-violet-500/40'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
              }`}
            >
              <Hand className="w-3.5 h-3.5" />
              双手 21点手势识别
            </button>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setSourceMode('static')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ${
                sourceMode === 'static'
                  ? 'bg-slate-700 text-slate-100'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
              }`}
            >
              <ImageIcon className="w-3.5 h-3.5" />
              图片测试
            </button>
            <button
              type="button"
              onClick={() => setSourceMode('webcam')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium ${
                sourceMode === 'webcam'
                  ? 'bg-emerald-500/20 text-emerald-200 border border-emerald-500/40'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800'
              }`}
            >
              {sourceMode === 'webcam' ? <CameraOff className="w-3.5 h-3.5" /> : <Camera className="w-3.5 h-3.5" />}
              开启 60fps 摄像头
            </button>
          </div>
        </div>

        {error && (
          <div className="rounded-xl bg-rose-950/50 border border-rose-500/45 px-4 py-3 text-xs text-rose-200">{error}</div>
        )}

        <div className="relative rounded-xl bg-[#070b13] border border-slate-800/80 min-h-[440px] flex items-center justify-center overflow-hidden">
          <video ref={videoRef} playsInline muted className="hidden" />
          <canvas ref={canvasRef} className="max-h-[540px] w-full object-contain" />

          {modelLoading && (
            <div className="absolute inset-0 bg-slate-950/75 flex flex-col items-center justify-center gap-2 text-cyan-300">
              <Loader2 className="w-7 h-7 animate-spin" />
              <span className="text-xs font-mono">正在加载浏览器端 MediaPipe WASM 模型...</span>
            </div>
          )}

          <div className="absolute top-3 left-3 flex items-center gap-2 px-3 py-1 rounded-full bg-slate-950/85 border border-slate-700 text-[11px] font-mono">
            <span className="w-2 h-2 rounded-full bg-cyan-400" />
            <span className="text-slate-200">BROWSER EDGE WASM/WebGL</span>
            <span className="text-cyan-300">{fps} FPS</span>
          </div>
          {modelReady && (
            <div className="absolute bottom-3 right-3 px-2.5 py-0.5 rounded bg-slate-950/80 border border-slate-800 text-[10px] font-mono text-slate-400">
              {modelReady}
            </div>
          )}
        </div>
      </div>

      {/* Right telemetry sidebar */}
      <div className="lg:col-span-4 space-y-4">
        <div className="rounded-xl bg-[#0e1525] border border-slate-800/90 p-4 space-y-3">
          <div className="text-xs font-semibold text-slate-200 uppercase tracking-wider">端侧实时推理说明</div>
          <p className="text-xs text-slate-400 leading-relaxed">
            本工作台完全在浏览器本地通过 <strong className="text-cyan-300">WASM + WebGL</strong> 推理，零网络往返延迟。点击上方「开启 60fps 摄像头」即可现场实测 3D 头部欧拉角与手势追踪。
          </p>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) {
                setSourceMode('static')
                setStaticImgUrl(URL.createObjectURL(f))
              }
              e.target.value = ''
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg border border-dashed border-slate-700 hover:border-cyan-400/70 bg-slate-900/50 text-xs text-slate-200"
          >
            <Upload className="w-3.5 h-3.5 text-cyan-400" />
            上传本地人像/手势图片测试
          </button>
        </div>

        {taskMode === 'face' ? (
          <div className="rounded-xl bg-[#0e1525] border border-slate-800/90 p-4 space-y-3">
            <div className="text-xs font-semibold text-slate-200 uppercase tracking-wider">3D 头部姿态 & 生物遥测</div>
            {faceMetrics ? (
              <div className="grid grid-cols-2 gap-2 font-mono text-xs">
                <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                  <div className="text-[10px] text-slate-400">Pitch (俯仰)</div>
                  <div className="text-rose-300 font-bold mt-0.5">{faceMetrics.pitch}°</div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                  <div className="text-[10px] text-slate-400">Yaw (偏航)</div>
                  <div className="text-emerald-300 font-bold mt-0.5">{faceMetrics.yaw}°</div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                  <div className="text-[10px] text-slate-400">Roll (滚转)</div>
                  <div className="text-cyan-300 font-bold mt-0.5">{faceMetrics.roll}°</div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                  <div className="text-[10px] text-slate-400">EAR 眼睑纵横比</div>
                  <div className={`font-bold mt-0.5 ${faceMetrics.isBlinking ? 'text-amber-300' : 'text-slate-100'}`}>
                    {faceMetrics.avgEar} {faceMetrics.isBlinking ? '(闭眼)' : ''}
                  </div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                  <div className="text-[10px] text-slate-400">MAR 张嘴比率</div>
                  <div className="text-slate-100 font-bold mt-0.5">{faceMetrics.mar}</div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                  <div className="text-[10px] text-slate-400">累计眨眼次数</div>
                  <div className="text-cyan-300 font-bold mt-0.5">{blinkCount} 次</div>
                </div>
              </div>
            ) : (
              <div className="text-xs text-slate-400">当前画面未检测到人脸。</div>
            )}
          </div>
        ) : (
          <div className="rounded-xl bg-[#0e1525] border border-slate-800/90 p-4 space-y-3">
            <div className="text-xs font-semibold text-slate-200 uppercase tracking-wider">手势几何识别结果</div>
            {handMetrics.length > 0 ? (
              <div className="space-y-2.5">
                {handMetrics.map((h, i) => (
                  <div key={i} className="p-3 rounded-lg bg-slate-900 border border-slate-800 space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-mono text-violet-300">{h.handedness} Hand</span>
                      <span className="text-xs font-semibold text-emerald-300">{h.gestureZh}</span>
                    </div>
                    <div className="grid grid-cols-3 gap-1.5 text-[11px] font-mono text-slate-400">
                      <div>伸指: <span className="text-slate-200">{h.extendedFingers}</span></div>
                      <div>捏合距: <span className="text-slate-200">{h.pinchDistance}</span></div>
                      <div>食指角: <span className="text-slate-200">{h.indexAngleDeg}°</span></div>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-xs text-slate-400">
                当前画面未检测到手部（建议开启摄像头在镜头前比划手掌、握拳、比耶或 OK 手势）。
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
