import React, { useRef, useState } from 'react'
import { MoveHorizontal } from 'lucide-react'

interface CompareSliderProps {
  beforeSrc: string
  afterSrc: string
  beforeLabel?: string
  afterLabel?: string
}

export const CompareSlider: React.FC<CompareSliderProps> = ({
  beforeSrc,
  afterSrc,
  beforeLabel = 'INPUT · 原图',
  afterLabel = 'OUTPUT · 结果',
}) => {
  const containerRef = useRef<HTMLDivElement>(null)
  const [percent, setPercent] = useState(50)
  const [dragging, setDragging] = useState(false)

  const updateFromClientX = (clientX: number) => {
    const el = containerRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    const pct = ((clientX - rect.left) / Math.max(rect.width, 1)) * 100
    setPercent(Math.max(2, Math.min(98, pct)))
  }

  return (
    <div
      ref={containerRef}
      className="relative w-full h-full min-h-[380px] flex items-center justify-center overflow-hidden select-none rounded-xl bg-[#070b13] border border-slate-800/80 cursor-ew-resize"
      onPointerDown={(e) => {
        setDragging(true)
        e.currentTarget.setPointerCapture(e.pointerId)
        updateFromClientX(e.clientX)
      }}
      onPointerMove={(e) => {
        if (dragging) updateFromClientX(e.clientX)
      }}
      onPointerUp={() => setDragging(false)}
      onPointerCancel={() => setDragging(false)}
    >
      {/* After (Output) full layer */}
      <img
        src={afterSrc}
        alt="Algorithm Output"
        draggable={false}
        className="max-h-[540px] w-full object-contain pointer-events-none"
      />

      {/* Before (Input) clipped layer */}
      <div
        className="absolute inset-0 flex items-center justify-center pointer-events-none"
        style={{ clipPath: `inset(0 ${100 - percent}% 0 0)` }}
      >
        <img
          src={beforeSrc}
          alt="Original Input"
          draggable={false}
          className="max-h-[540px] w-full object-contain"
        />
      </div>

      {/* Divider line & reticle handle */}
      <div
        className="absolute top-0 bottom-0 w-0.5 bg-cyan-400 shadow-[0_0_12px_rgba(34,211,238,0.85)] pointer-events-none"
        style={{ left: `${percent}%` }}
      >
        <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-9 h-9 rounded-full bg-[#0b1220]/95 border-2 border-cyan-400 flex items-center justify-center shadow-lg">
          <MoveHorizontal className="w-4 h-4 text-cyan-300" />
        </div>
      </div>

      {/* Corner telemetry labels */}
      <div className="absolute top-3 left-3 px-2.5 py-1 rounded-md bg-slate-950/80 border border-slate-700/80 text-[11px] font-mono tracking-wider text-slate-200 backdrop-blur-sm pointer-events-none">
        {beforeLabel}
      </div>
      <div className="absolute top-3 right-3 px-2.5 py-1 rounded-md bg-cyan-950/80 border border-cyan-500/40 text-[11px] font-mono tracking-wider text-cyan-200 backdrop-blur-sm pointer-events-none">
        {afterLabel}
      </div>
      <div className="absolute bottom-3 left-1/2 -translate-x-1/2 px-2.5 py-0.5 rounded-full bg-slate-950/75 border border-slate-800 text-[10px] font-mono text-slate-400 pointer-events-none">
        左右拖动卷帘对比 · {Math.round(percent)}%
      </div>
    </div>
  )
}
