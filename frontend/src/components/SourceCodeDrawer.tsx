import React, { useEffect, useState } from 'react'
import { BookOpen, Check, Code2, Copy, FileCode2, X } from 'lucide-react'
import { fetchSourceCode } from '../api/client'
import type { SourceCodeResponse } from '../types/cv'
import faceHandSourceRaw from '../algorithms/faceHandEngine.ts?raw'

interface SourceCodeDrawerProps {
  open: boolean
  demoId: string
  demoTitle: string
  onClose: () => void
}

const FACE_HAND_MATH = `### 核心数学原理：468 点 3D 面部姿态与手部关节几何
1. **3D 头部欧拉角解算**：MediaPipe FaceLandmarker 在浏览器 WASM/WebGL 中实时输出 4×4 刚体变换矩阵 $M$，提取旋转子矩阵 $R \\in SO(3)$ 后通过 ZYX 旋转分解求解俯仰角 Pitch、偏航角 Yaw 与滚转角 Roll，并在鼻尖投影 3D XYZ 空间坐标轴。
2. **EAR 眨眼监测**：基于上下眼睑关键点欧氏距离比值 $\\text{EAR} = (\\|p_2-p_6\\| + \\|p_3-p_5\\|) / (2\\|p_1-p_4\\|)$ 实时判别眨眼事件。
3. **21 点手势几何引擎**：利用掌心与各手指近端/指尖关节向量夹角及指尖伸展比判定手势类别（Open Palm / Fist / Victory / Thumbs Up / OK / Pinch），零后端延迟跑满 30~60 FPS。`

export const SourceCodeDrawer: React.FC<SourceCodeDrawerProps> = ({
  open,
  demoId,
  demoTitle,
  onClose,
}) => {
  const [data, setData] = useState<SourceCodeResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    if (!open) return
    if (demoId === 'face-hand-3d') {
      setData({
        demo_id: 'face-hand-3d',
        filename: 'faceHandEngine.ts',
        relative_path: 'frontend/src/algorithms/faceHandEngine.ts',
        language: 'typescript',
        line_count: faceHandSourceRaw.split('\n').length,
        code: faceHandSourceRaw,
        math_notes: FACE_HAND_MATH,
      })
      setError(null)
      return
    }

    let cancelled = false
    setLoading(true)
    setError(null)
    fetchSourceCode(demoId)
      .then((res) => {
        if (!cancelled) setData(res)
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err))
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [open, demoId])

  if (!open) return null

  const handleCopy = async () => {
    if (!data) return
    await navigator.clipboard.writeText(data.code)
    setCopied(true)
    setTimeout(() => setCopied(false), 1800)
  }

  const lines = data ? data.code.split('\n') : []

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-slate-950/75 backdrop-blur-sm">
      <div className="w-full max-w-3xl h-full bg-[#0b111e] border-l border-slate-800 flex flex-col shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-4 border-b border-slate-800 bg-[#0e1628]">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-lg bg-cyan-500/15 border border-cyan-500/35 flex items-center justify-center shrink-0">
              <Code2 className="w-4 h-4 text-cyan-300" />
            </div>
            <div className="min-w-0">
              <h3 className="text-sm font-semibold text-slate-100 truncate">
                真实运行源码与数学原理 · {demoTitle}
              </h3>
              {data && (
                <div className="flex items-center gap-2 text-[11px] font-mono text-slate-400 mt-0.5">
                  <FileCode2 className="w-3 h-3 text-cyan-400" />
                  <span className="truncate">{data.relative_path}</span>
                  <span>·</span>
                  <span>{data.line_count} 行</span>
                </div>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {data && (
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                {copied ? '已复制' : '复制源码'}
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              className="p-1.5 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-slate-800 transition-colors"
              aria-label="关闭源码抽屉"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {loading && <div className="text-xs text-slate-400 font-mono">正在读取真实算法源文件...</div>}
          {error && <div className="text-xs text-rose-400 bg-rose-950/40 border border-rose-500/40 p-3 rounded-lg">{error}</div>}

          {data && (
            <>
              {data.math_notes && (
                <div className="rounded-xl bg-cyan-950/20 border border-cyan-500/25 p-4 space-y-2">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-cyan-300">
                    <BookOpen className="w-3.5 h-3.5" />
                    <span>算法架构与数学要点（所见即所跑）</span>
                  </div>
                  <div className="text-xs text-slate-300 whitespace-pre-wrap leading-relaxed">
                    {data.math_notes}
                  </div>
                </div>
              )}

              <div className="rounded-xl bg-[#070b13] border border-slate-800 overflow-hidden">
                <div className="px-3.5 py-2 border-b border-slate-800 bg-slate-900/70 flex items-center justify-between text-[11px] font-mono text-slate-400">
                  <span>{data.filename}</span>
                  <span className="uppercase text-cyan-400">{data.language} · LIVE SOURCE</span>
                </div>
                <div className="overflow-x-auto p-3 text-[12px] font-mono leading-5">
                  <table className="w-full border-collapse">
                    <tbody>
                      {lines.map((line, idx) => (
                        <tr key={idx} className="hover:bg-slate-800/30">
                          <td className="select-none pr-4 text-right text-slate-600 align-top w-10">
                            {idx + 1}
                          </td>
                          <td className="whitespace-pre text-slate-200">{line || ' '}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}
