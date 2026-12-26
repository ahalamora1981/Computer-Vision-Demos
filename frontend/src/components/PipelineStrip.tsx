import React from 'react'
import { Clock, Layers } from 'lucide-react'
import type { StepResult } from '../types/cv'

interface PipelineStripProps {
  steps: StepResult[]
  selectedStepId: string | null
  totalDurationMs: number
  onSelectStep: (stepId: string) => void
}

const BAR_COLORS = ['bg-cyan-400', 'bg-emerald-400', 'bg-amber-400', 'bg-violet-400', 'bg-sky-400']

export const PipelineStrip: React.FC<PipelineStripProps> = ({
  steps,
  selectedStepId,
  totalDurationMs,
  onSelectStep,
}) => {
  if (!steps.length) return null
  const sumSteps = steps.reduce((acc, s) => acc + Math.max(s.duration_ms, 0.2), 0)

  return (
    <div className="rounded-xl bg-[#0e1525] border border-slate-800/90 p-3.5 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-semibold text-slate-200 tracking-wide">
          <Layers className="w-3.5 h-3.5 text-cyan-400" />
          <span>白盒算法流水线拆解（点击任意中间步骤在大画布检视）</span>
        </div>
        <div className="flex items-center gap-1.5 text-[11px] font-mono text-cyan-300 bg-cyan-950/50 border border-cyan-500/30 px-2 py-0.5 rounded-md">
          <Clock className="w-3 h-3" />
          <span>总耗时 {totalDurationMs.toFixed(1)} ms</span>
        </div>
      </div>

      {/* Latency proportion bar */}
      <div className="h-1.5 w-full rounded-full bg-slate-900 overflow-hidden flex gap-0.5">
        {steps.map((step, i) => (
          <div
            key={step.id}
            style={{ width: `${Math.max((Math.max(step.duration_ms, 0.2) / sumSteps) * 100, 4)}%` }}
            className={`${BAR_COLORS[i % BAR_COLORS.length]} transition-all`}
            title={`${step.title}: ${step.duration_ms} ms`}
          />
        ))}
      </div>

      {/* Filmstrip cards */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
        {steps.map((step, i) => {
          const active = selectedStepId === step.id
          return (
            <button
              key={step.id}
              type="button"
              onClick={() => onSelectStep(step.id)}
              className={`group text-left rounded-lg overflow-hidden border transition-all ${
                active
                  ? 'border-cyan-400 bg-cyan-950/25 ring-1 ring-cyan-400/50'
                  : 'border-slate-800 bg-slate-900/70 hover:border-slate-600'
              }`}
            >
              <div className="relative aspect-video bg-[#070b13] overflow-hidden">
                <img
                  src={step.image}
                  alt={step.title}
                  className="w-full h-full object-cover group-hover:scale-[1.03] transition-transform duration-200"
                />
                <span
                  className={`absolute top-1.5 right-1.5 px-1.5 py-0.5 rounded text-[10px] font-mono bg-slate-950/85 border border-slate-700 text-slate-200`}
                >
                  {step.duration_ms.toFixed(1)}ms
                </span>
                <span
                  className={`absolute bottom-1.5 left-1.5 w-2 h-2 rounded-full ${BAR_COLORS[i % BAR_COLORS.length]}`}
                />
              </div>
              <div className="p-2">
                <div className={`text-[11px] font-medium truncate ${active ? 'text-cyan-200' : 'text-slate-200'}`}>
                  {step.title}
                </div>
                <p className="text-[10px] text-slate-400 line-clamp-2 mt-0.5 leading-relaxed">
                  {step.description}
                </p>
              </div>
            </button>
          )
        })}
      </div>
    </div>
  )
}
