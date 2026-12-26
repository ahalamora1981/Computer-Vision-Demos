import React, { useState } from 'react'
import { ArrowLeft, Code2, Cpu, ExternalLink, FlaskConical } from 'lucide-react'
import { SourceCodeDrawer } from '../components/SourceCodeDrawer'
import { FaceHandWorkbench } from '../demos/FaceHandWorkbench'
import { OpticalFlowWorkbench } from '../demos/OpticalFlowWorkbench'
import { StandardWorkbench } from '../demos/StandardWorkbench'
import { YoloWorkbench } from '../demos/YoloWorkbench'
import type { DemoMetadata } from '../types/cv'

interface DemoWorkbenchPageProps {
  demo: DemoMetadata
  allDemos: DemoMetadata[]
  onBack: () => void
  onSelectDemo: (demoId: string) => void
}

export const DemoWorkbenchPage: React.FC<DemoWorkbenchPageProps> = ({
  demo,
  allDemos,
  onBack,
  onSelectDemo,
}) => {
  const [sourceOpen, setSourceOpen] = useState(false)

  const renderWorkbench = () => {
    if (demo.id === 'yolo-detect') return <YoloWorkbench demo={demo} />
    if (demo.id === 'face-hand-3d') return <FaceHandWorkbench demo={demo} />
    if (demo.id === 'optical-flow') return <OpticalFlowWorkbench demo={demo} />
    return <StandardWorkbench demo={demo} />
  }

  return (
    <div className="min-h-screen bg-[#090d16]">
      {/* Sticky workbench header */}
      <header className="sticky top-0 z-30 border-b border-slate-800/85 bg-[#090d16]/90 backdrop-blur-md">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={onBack}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-900 hover:bg-slate-800 text-slate-200 border border-slate-700/80 transition-colors shrink-0"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Gallery 大厅</span>
            </button>

            <div className="h-5 w-px bg-slate-800 hidden sm:block" />

            <div className="flex items-center gap-2 min-w-0">
              <FlaskConical className="w-4 h-4 text-cyan-400 shrink-0 hidden md:block" />
              <select
                aria-label="切换 CV 案例"
                value={demo.id}
                onChange={(e) => onSelectDemo(e.target.value)}
                className="rounded-lg bg-[#0e1525] border border-slate-700/80 px-2.5 py-1 text-xs font-semibold text-slate-100 focus:border-cyan-400 focus:outline-none max-w-[240px] sm:max-w-xs truncate"
              >
                {allDemos.map((d) => (
                  <option key={d.id} value={d.id}>
                    [{d.category_label}] {d.title}
                  </option>
                ))}
              </select>
              <span className="hidden lg:inline-flex items-center gap-1 px-2 py-0.5 rounded bg-cyan-950/60 border border-cyan-500/30 text-[11px] font-mono text-cyan-300 shrink-0">
                <Cpu className="w-3 h-3" />
                {demo.runtime_badge}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setSourceOpen(true)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-200 border border-cyan-500/40 transition-colors"
            >
              <Code2 className="w-3.5 h-3.5" />
              <span>查看真实源码与原理</span>
            </button>
            <a
              href="/docs"
              target="_blank"
              rel="noreferrer"
              className="hidden sm:inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-mono bg-slate-900 hover:bg-slate-800 text-slate-300 border border-slate-700/80"
            >
              <span>/docs</span>
              <ExternalLink className="w-3 h-3 text-cyan-400" />
            </a>
          </div>
        </div>
      </header>

      {/* Main workbench container */}
      <main className="max-w-[1440px] mx-auto px-4 sm:px-6 py-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2 pb-1">
          <div>
            <h1 className="text-lg sm:text-xl font-bold text-white flex items-center gap-2.5">
              <span>{demo.title}</span>
              <span className="text-xs font-mono font-normal text-slate-400">{demo.subtitle}</span>
            </h1>
            <p className="text-xs text-slate-400 mt-1">{demo.description}</p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {demo.tags.map((t) => (
              <span
                key={t}
                className="px-2 py-0.5 rounded bg-slate-900 border border-slate-800 text-[10px] font-mono text-slate-300"
              >
                {t}
              </span>
            ))}
          </div>
        </div>

        {renderWorkbench()}
      </main>

      <SourceCodeDrawer
        open={sourceOpen}
        demoId={demo.id}
        demoTitle={demo.title}
        onClose={() => setSourceOpen(false)}
      />
    </div>
  )
}
