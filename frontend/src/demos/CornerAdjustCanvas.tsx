import React, { useRef, useState } from 'react'
import { Crosshair, RotateCcw } from 'lucide-react'

interface CornerAdjustCanvasProps {
  imageSrc: string
  corners: [number, number][]
  onCornersCommit: (corners: [number, number][]) => void
  onResetAuto: () => void
}

const LABELS = ['1:TL', '2:TR', '3:BR', '4:BL']
const COLORS = ['#22d3ee', '#34d399', '#fbbf24', '#c084fc']

export const CornerAdjustCanvas: React.FC<CornerAdjustCanvasProps> = ({
  imageSrc,
  corners,
  onCornersCommit,
  onResetAuto,
}) => {
  const boxRef = useRef<HTMLDivElement>(null)
  const [localCorners, setLocalCorners] = useState<[number, number][]>(corners)
  const [activeIdx, setActiveIdx] = useState<number | null>(null)

  React.useEffect(() => {
    if (activeIdx === null && corners.length === 4) {
      setLocalCorners(corners)
    }
  }, [corners, activeIdx])

  const updateCorner = (idx: number, clientX: number, clientY: number) => {
    const el = boxRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    const nx = Math.max(0.01, Math.min(0.99, (clientX - rect.left) / Math.max(rect.width, 1)))
    const ny = Math.max(0.01, Math.min(0.99, (clientY - rect.top) / Math.max(rect.height, 1)))
    setLocalCorners((prev) => prev.map((c, i) => (i === idx ? [Number(nx.toFixed(4)), Number(ny.toFixed(4))] : c)))
  }

  const ptsString = localCorners.map(([x, y]) => `${(x * 100).toFixed(2)},${(y * 100).toFixed(2)}`).join(' ')

  return (
    <div className="space-y-2.5">
      <div className="flex items-center justify-between text-xs px-1">
        <div className="flex items-center gap-1.5 text-cyan-300">
          <Crosshair className="w-3.5 h-3.5" />
          <span>直接拖动下方 4 个角点手柄，松手自动重算单应矩阵 H 并更新矫正结果</span>
        </div>
        <button
          type="button"
          onClick={onResetAuto}
          className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-[11px]"
        >
          <RotateCcw className="w-3 h-3" />
          重置为自动检测角点
        </button>
      </div>

      <div className="relative w-full flex items-center justify-center rounded-xl bg-[#070b13] border border-slate-800/80 p-2 select-none">
        <div
          ref={boxRef}
          className="relative inline-block max-h-[500px]"
          onPointerMove={(e) => {
            if (activeIdx !== null) updateCorner(activeIdx, e.clientX, e.clientY)
          }}
          onPointerUp={() => {
            if (activeIdx !== null) {
              setActiveIdx(null)
              onCornersCommit(localCorners)
            }
          }}
        >
          <img
            src={imageSrc}
            alt="Corner adjustment view"
            draggable={false}
            className="block max-h-[480px] w-auto rounded-lg pointer-events-none"
          />

          {/* Polygon wireframe overlay */}
          <svg
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
            className="absolute inset-0 w-full h-full pointer-events-none"
          >
            <polygon
              points={ptsString}
              fill="rgba(34, 211, 238, 0.16)"
              stroke="#22d3ee"
              strokeWidth="0.6"
            />
          </svg>

          {/* 4 draggable handles */}
          {localCorners.map(([nx, ny], idx) => (
            <div
              key={idx}
              style={{
                left: `${nx * 100}%`,
                top: `${ny * 100}%`,
                borderColor: COLORS[idx],
              }}
              onPointerDown={(e) => {
                e.stopPropagation()
                setActiveIdx(idx)
                ;(e.currentTarget.parentElement as HTMLElement)?.setPointerCapture(e.pointerId)
              }}
              className="absolute -translate-x-1/2 -translate-y-1/2 w-6 h-6 rounded-full bg-slate-950/90 border-2 shadow-lg cursor-grab active:cursor-grabbing flex items-center justify-center hover:scale-125 transition-transform"
            >
              <span className="w-2 h-2 rounded-full" style={{ backgroundColor: COLORS[idx] }} />
              <span
                className="absolute -top-6 left-1/2 -translate-x-1/2 px-1.5 py-0.5 rounded bg-slate-950/90 text-[10px] font-mono whitespace-nowrap border border-slate-700"
                style={{ color: COLORS[idx] }}
              >
                {LABELS[idx]}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
