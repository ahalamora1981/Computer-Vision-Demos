import React from 'react'
import { RotateCcw, Sliders } from 'lucide-react'
import type { ParamSpec } from '../types/cv'

interface ParameterPanelProps {
  specs: ParamSpec[]
  values: Record<string, unknown>
  onChange: (name: string, value: unknown) => void
  onReset: () => void
  disabled?: boolean
}

export const ParameterPanel: React.FC<ParameterPanelProps> = ({
  specs,
  values,
  onChange,
  onReset,
  disabled = false,
}) => {
  if (!specs.length) return null

  return (
    <div className="rounded-xl bg-[#0e1525] border border-slate-800/90 p-4 space-y-3.5">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 text-xs font-semibold text-slate-200 uppercase tracking-wider">
          <Sliders className="w-3.5 h-3.5 text-cyan-400" />
          <span>实时算法超参台</span>
        </div>
        <button
          type="button"
          onClick={onReset}
          disabled={disabled}
          className="inline-flex items-center gap-1 text-[11px] text-slate-400 hover:text-cyan-300 transition-colors disabled:opacity-50"
        >
          <RotateCcw className="w-3 h-3" />
          恢复默认
        </button>
      </div>

      <div className="space-y-3">
        {specs.map((spec) => {
          const val = values[spec.name] ?? spec.default

          if (spec.type === 'toggle') {
            const checked = Boolean(val)
            return (
              <div
                key={spec.name}
                className="flex items-start justify-between gap-3 p-2.5 rounded-lg bg-slate-900/70 border border-slate-800/80"
              >
                <div className="space-y-0.5">
                  <div className="text-xs font-medium text-slate-200">{spec.label}</div>
                  {spec.description && <p className="text-[11px] text-slate-400 leading-snug">{spec.description}</p>}
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={checked}
                  disabled={disabled}
                  onClick={() => onChange(spec.name, !checked)}
                  className={`relative shrink-0 inline-flex h-5 w-9 items-center rounded-full transition-colors ${
                    checked ? 'bg-cyan-500' : 'bg-slate-700'
                  }`}
                >
                  <span
                    className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform ${
                      checked ? 'translate-x-4.5' : 'translate-x-1'
                    }`}
                  />
                </button>
              </div>
            )
          }

          if (spec.type === 'select') {
            return (
              <div key={spec.name} className="space-y-1.5">
                <label className="block text-xs text-slate-300 font-medium">{spec.label}</label>
                <select
                  value={String(val)}
                  disabled={disabled}
                  onChange={(e) => onChange(spec.name, e.target.value)}
                  className="w-full rounded-lg bg-slate-900 border border-slate-700/80 px-2.5 py-1.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                >
                  {spec.options.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>
            )
          }

          const numVal = Number(val)
          return (
            <div key={spec.name} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-300">{spec.label}</span>
                <span className="font-mono text-cyan-300 bg-slate-900 px-1.5 py-0.5 rounded border border-slate-800 text-[11px]">
                  {Number.isInteger(spec.step ?? 1) ? numVal : numVal.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={spec.min ?? 0}
                max={spec.max ?? 100}
                step={spec.step ?? 1}
                value={numVal}
                disabled={disabled}
                onChange={(e) => onChange(spec.name, Number(e.target.value))}
                className="w-full accent-cyan-400 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
            </div>
          )
        })}
      </div>
    </div>
  )
}
