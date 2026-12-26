import React from 'react'
import { Activity, AlertTriangle, CheckCircle2, Info, ShieldAlert } from 'lucide-react'
import type { AlgorithmResult, VerdictLevel } from '../types/cv'

interface MetricsPanelProps {
  result: AlgorithmResult | null
}

const VERDICT_STYLES: Record<VerdictLevel, { box: string; text: string; Icon: React.FC<{ className?: string }> }> = {
  success: {
    box: 'bg-emerald-950/40 border-emerald-500/40',
    text: 'text-emerald-300',
    Icon: CheckCircle2,
  },
  danger: {
    box: 'bg-rose-950/45 border-rose-500/45',
    text: 'text-rose-300',
    Icon: ShieldAlert,
  },
  warning: {
    box: 'bg-amber-950/40 border-amber-500/45',
    text: 'text-amber-300',
    Icon: AlertTriangle,
  },
  info: {
    box: 'bg-cyan-950/40 border-cyan-500/40',
    text: 'text-cyan-300',
    Icon: Info,
  },
}

const VALUE_HIGHLIGHT: Record<string, string> = {
  default: 'text-slate-100',
  info: 'text-cyan-300',
  success: 'text-emerald-300',
  warning: 'text-amber-300',
  danger: 'text-rose-300',
}

const HistogramSvg: React.FC<{ before: number[]; after: number[] }> = ({ before, after }) => {
  const maxVal = Math.max(1, ...before, ...after)
  const w = 280
  const h = 76

  const toPoints = (arr: number[]) =>
    arr
      .map((v, i) => {
        const x = (i / Math.max(1, arr.length - 1)) * w
        const y = h - (v / maxVal) * (h - 6)
        return `${x.toFixed(1)},${y.toFixed(1)}`
      })
      .join(' ')

  return (
    <div className="rounded-lg bg-slate-950/80 border border-slate-800 p-2.5 space-y-1.5">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-slate-300 font-medium">亮度直方图演化（64-bin）</span>
        <div className="flex items-center gap-2.5 font-mono text-[10px]">
          <span className="text-slate-400">━ 增强前</span>
          <span className="text-cyan-400">━ 增强后</span>
        </div>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-20 overflow-visible">
        <polyline fill="none" stroke="#64748b" strokeWidth="1.4" strokeDasharray="3 2" points={toPoints(before)} />
        <polyline fill="none" stroke="#22d3ee" strokeWidth="1.8" points={toPoints(after)} />
      </svg>
    </div>
  )
}

export const MetricsPanel: React.FC<MetricsPanelProps> = ({ result }) => {
  if (!result) {
    return (
      <div className="rounded-xl bg-[#0e1525] border border-slate-800/90 p-4 text-xs text-slate-400">
        正在等待算法执行结果...
      </div>
    )
  }

  const vStyle = result.verdict ? VERDICT_STYLES[result.verdict.level] : null
  const homography = result.extra?.homography_matrix
  const defects = result.extra?.defects
  const histograms = result.extra?.histograms

  return (
    <div className="rounded-xl bg-[#0e1525] border border-slate-800/90 p-4 space-y-3.5">
      <div className="flex items-center gap-2 text-xs font-semibold text-slate-200 uppercase tracking-wider">
        <Activity className="w-3.5 h-3.5 text-cyan-400" />
        <span>量化指标与诊断输出</span>
      </div>

      {/* Verdict banner */}
      {result.verdict && vStyle && (
        <div className={`rounded-lg border p-3 ${vStyle.box}`}>
          <div className="flex items-center justify-between gap-2">
            <div className={`flex items-center gap-1.5 text-xs font-bold font-mono tracking-wide ${vStyle.text}`}>
              <vStyle.Icon className="w-4 h-4 shrink-0" />
              <span>{result.verdict.label}</span>
            </div>
            {typeof result.verdict.score === 'number' && (
              <span className={`font-mono text-sm font-bold ${vStyle.text}`}>
                {result.verdict.score.toFixed(1)}
              </span>
            )}
          </div>
          {result.verdict.detail && (
            <p className="text-[11px] text-slate-300 mt-1.5 leading-relaxed">{result.verdict.detail}</p>
          )}
        </div>
      )}

      {/* Structured telemetry cards */}
      <div className="grid grid-cols-2 gap-2">
        {result.metrics.map((m) => (
          <div
            key={m.key}
            className="rounded-lg bg-slate-900/80 border border-slate-800/90 px-2.5 py-2"
          >
            <div className="text-[10px] text-slate-400 truncate">{m.label}</div>
            <div className={`font-mono text-xs font-semibold mt-0.5 truncate ${VALUE_HIGHLIGHT[m.highlight] ?? 'text-slate-100'}`}>
              {m.value}
              {m.unit && <span className="text-[10px] font-normal text-slate-400 ml-1">{m.unit}</span>}
            </div>
          </div>
        ))}
      </div>

      {/* 3x3 Homography Matrix */}
      {Array.isArray(homography) && homography.length === 3 && (
        <div className="rounded-lg bg-slate-950/80 border border-slate-800 p-2.5 space-y-1.5">
          <div className="text-[11px] text-slate-300 font-medium">3×3 单应性矩阵 (Homography Matrix H)</div>
          <div className="grid grid-cols-3 gap-1 font-mono text-[10px] text-cyan-200 bg-slate-900/70 p-2 rounded border-l-2 border-r-2 border-cyan-500/50">
            {homography.flat().map((num, idx) => (
              <div key={idx} className="text-right pr-1">
                {Number(num).toFixed(4)}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Luminance Histograms */}
      {histograms?.before && histograms?.after && (
        <HistogramSvg before={histograms.before} after={histograms.after} />
      )}

      {/* AOI Defect Metrology Table */}
      {Array.isArray(defects) && defects.length > 0 && (
        <div className="rounded-lg bg-slate-950/80 border border-slate-800 overflow-hidden">
          <div className="px-2.5 py-1.5 text-[11px] font-medium text-slate-300 border-b border-slate-800 bg-slate-900/60">
            检出瑕疵明细表 ({defects.length})
          </div>
          <div className="max-h-40 overflow-y-auto">
            <table className="w-full text-[11px] font-mono">
              <thead className="text-slate-400 bg-slate-900/40">
                <tr>
                  <th className="text-left px-2 py-1">ID</th>
                  <th className="text-left px-2 py-1">类型</th>
                  <th className="text-right px-2 py-1">面积</th>
                  <th className="text-right px-2 py-1">中心</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {defects.map((d) => (
                  <tr key={d.id} className="text-slate-200">
                    <td className="px-2 py-1 text-rose-400 font-semibold">{d.id}</td>
                    <td className="px-2 py-1 font-sans text-slate-300">{d.kind}</td>
                    <td className="px-2 py-1 text-right">{d.area_px}px²</td>
                    <td className="px-2 py-1 text-right text-slate-400">
                      {Math.round(d.center[0])},{Math.round(d.center[1])}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
