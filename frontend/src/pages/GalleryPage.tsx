import React, { useMemo, useState } from 'react'
import {
  ArrowUpRight,
  Camera,
  Cpu,
  ExternalLink,
  FlaskConical,
  Layers,
  Search,
  Sparkles,
} from 'lucide-react'
import type { DemoMetadata, HealthInfo } from '../types/cv'

interface GalleryPageProps {
  demos: DemoMetadata[]
  health: HealthInfo | null
  onSelectDemo: (demoId: string) => void
}

const CATEGORIES = [
  { id: 'all', label: '全部案例 (9)' },
  { id: 'geometry', label: '几何与文档视觉' },
  { id: 'forensics', label: '频域防伪与工业质检' },
  { id: 'deep_learning', label: '深度学习与实时交互' },
] as const

const CATEGORY_ACCENT: Record<string, string> = {
  geometry: 'text-sky-300 bg-sky-950/70 border-sky-500/35',
  forensics: 'text-amber-300 bg-amber-950/70 border-amber-500/35',
  deep_learning: 'text-emerald-300 bg-emerald-950/70 border-emerald-500/35',
}

export const GalleryPage: React.FC<GalleryPageProps> = ({ demos, health, onSelectDemo }) => {
  const [category, setCategory] = useState<string>('all')
  const [query, setQuery] = useState('')

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return demos.filter((d) => {
      if (category !== 'all' && d.category !== category) return false
      if (!q) return true
      return (
        d.title.toLowerCase().includes(q) ||
        d.subtitle.toLowerCase().includes(q) ||
        d.description.toLowerCase().includes(q) ||
        d.tags.some((t) => t.toLowerCase().includes(q))
      )
    })
  }, [demos, category, query])

  return (
    <div className="min-h-screen bg-[#090d16] lab-grid-bg">
      {/* Top Navbar */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#090d16]/85 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-5 h-15 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center shadow-[0_0_16px_rgba(6,182,212,0.45)]">
              <FlaskConical className="w-4.5 h-4.5 text-slate-950" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-bold tracking-wide text-slate-100">VisionLab</span>
                <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">
                  WHITE-BOX CV GALLERY
                </span>
              </div>
              <p className="text-[11px] text-slate-400 hidden sm:block">
                交互式计算机视觉算法白盒实验室 · 传统几何 / 频域质检 / 端侧 ONNX & WASM
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {health && (
              <div className="hidden md:flex items-center gap-2 px-3 py-1 rounded-full bg-slate-900/90 border border-slate-800 text-[11px] font-mono text-slate-300">
                <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                <span>Py {health.python_version}</span>
                <span className="text-slate-600">·</span>
                <span>OpenCV {health.opencv_version}</span>
                <span className="text-slate-600">·</span>
                <span className="text-cyan-300">ORT {health.onnxruntime_version}</span>
              </div>
            )}
            <a
              href="/docs"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-mono bg-slate-900 hover:bg-slate-800 text-slate-200 border border-slate-700/80 transition-colors"
            >
              <span>API /docs</span>
              <ExternalLink className="w-3 h-3 text-cyan-400" />
            </a>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-5 py-8 space-y-7">
        {/* Hero section */}
        <section className="relative overflow-hidden rounded-2xl bg-gradient-to-br from-[#0f172a] via-[#0c1322] to-[#09121e] border border-slate-800/90 p-6 sm:p-8 shadow-2xl">
          <div className="absolute -top-24 -right-24 w-72 h-72 rounded-full bg-cyan-500/10 blur-3xl pointer-events-none" />
          <div className="relative flex flex-col lg:flex-row lg:items-end justify-between gap-6">
            <div className="space-y-3 max-w-2xl">
              <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-cyan-950/60 border border-cyan-500/30 text-[11px] font-mono text-cyan-300">
                <Sparkles className="w-3.5 h-3.5" />
                <span>FULL-STACK COMPUTER VISION BENCHMARK SUITE</span>
              </div>
              <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-white">
                计算机视觉全栈能力演练场
              </h1>
              <p className="text-sm text-slate-300 leading-relaxed">
                汇集 <strong className="text-cyan-300">9 大工业级视觉应用</strong>：从单应矩阵透视矫正、RANSAC 内外点拼接、2D FFT 翻拍摩尔纹频谱检测、AOI 模板对齐质检，到零 PyTorch 依赖的纯 CPU <span className="font-mono text-emerald-300">ONNX Runtime</span> 推理与 60fps 浏览器 <span className="font-mono text-violet-300">MediaPipe WASM</span> 3D 姿态追踪。每个案例均可<strong className="text-white">实时调参、检视全流程中间图，并一键审阅真实运行源码</strong>。
              </p>
            </div>

            <div className="grid grid-cols-3 gap-2.5 shrink-0">
              <div className="rounded-xl bg-slate-950/70 border border-slate-800 px-3.5 py-2.5">
                <div className="text-[10px] font-mono text-slate-400">CV MODULES</div>
                <div className="text-xl font-bold font-mono text-cyan-300 mt-0.5">{demos.length}</div>
                <div className="text-[10px] text-slate-400">白盒可交互</div>
              </div>
              <div className="rounded-xl bg-slate-950/70 border border-slate-800 px-3.5 py-2.5">
                <div className="text-[10px] font-mono text-slate-400">ONNX MODELS</div>
                <div className="text-xl font-bold font-mono text-emerald-300 mt-0.5">
                  {health ? Object.values(health.models).filter((m) => m.ready).length : 2}/2
                </div>
                <div className="text-[10px] text-slate-400">纯 CPU 毫秒级</div>
              </div>
              <div className="rounded-xl bg-slate-950/70 border border-slate-800 px-3.5 py-2.5">
                <div className="text-[10px] font-mono text-slate-400">LIVE STREAM</div>
                <div className="text-xl font-bold font-mono text-amber-300 mt-0.5">WS+WASM</div>
                <div className="text-[10px] text-slate-400">支持摄像头实测</div>
              </div>
            </div>
          </div>
        </section>

        {/* Filter & Search Bar */}
        <section className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {CATEGORIES.map((c) => {
              const active = category === c.id
              return (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => setCategory(c.id)}
                  className={`px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all ${
                    active
                      ? 'bg-cyan-500 text-slate-950 font-semibold shadow-[0_0_14px_rgba(6,182,212,0.35)]'
                      : 'bg-[#0e1525] text-slate-300 border border-slate-800 hover:border-slate-600'
                  }`}
                >
                  {c.label}
                </button>
              )
            })}
          </div>

          <div className="relative w-full sm:w-64">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="搜索算法、标签 (如 FFT / YOLO)..."
              className="w-full rounded-lg bg-[#0e1525] border border-slate-800 pl-8 pr-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
            />
          </div>
        </section>

        {/* 9-Card Gallery Grid */}
        <section className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
          {filtered.map((demo) => (
            <button
              key={demo.id}
              type="button"
              onClick={() => onSelectDemo(demo.id)}
              className="group text-left rounded-2xl bg-[#0e1525]/95 border border-slate-800/90 hover:border-cyan-500/60 overflow-hidden flex flex-col transition-all duration-200 hover:-translate-y-0.5 hover:shadow-[0_12px_30px_rgba(6,182,212,0.12)]"
            >
              {/* Preview image */}
              <div className="relative aspect-[16/9] w-full bg-[#070b13] overflow-hidden border-b border-slate-800/80">
                {demo.thumbnail_url ? (
                  <img
                    src={demo.thumbnail_url}
                    alt={demo.title}
                    className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-500"
                  />
                ) : (
                  <div className="w-full h-full flex items-center justify-center text-slate-600">
                    <Layers className="w-10 h-10" />
                  </div>
                )}
                <div className="absolute inset-0 bg-gradient-to-t from-[#0e1525] via-transparent to-slate-950/30" />

                {/* Category & Runtime Badges */}
                <div className="absolute top-2.5 left-2.5 flex items-center gap-1.5">
                  <span
                    className={`px-2 py-0.5 rounded-md text-[10px] font-medium border backdrop-blur-sm ${
                      CATEGORY_ACCENT[demo.category] ?? 'text-slate-200 bg-slate-900/80 border-slate-700'
                    }`}
                  >
                    {demo.category_label}
                  </span>
                </div>
                <div className="absolute top-2.5 right-2.5 flex items-center gap-1.5">
                  {demo.supports_webcam && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[10px] font-mono bg-emerald-950/85 text-emerald-300 border border-emerald-500/40 backdrop-blur-sm">
                      <Camera className="w-2.5 h-2.5" />
                      CAM
                    </span>
                  )}
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[10px] font-mono bg-slate-950/85 text-cyan-200 border border-slate-700 backdrop-blur-sm">
                    <Cpu className="w-2.5 h-2.5 text-cyan-400" />
                    {demo.runtime_badge}
                  </span>
                </div>
              </div>

              {/* Card content */}
              <div className="p-4 flex-1 flex flex-col justify-between space-y-3">
                <div className="space-y-1.5">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h2 className="text-base font-semibold text-slate-100 group-hover:text-cyan-300 transition-colors">
                        {demo.title}
                      </h2>
                      <div className="text-[11px] font-mono text-slate-500">{demo.subtitle}</div>
                    </div>
                    <ArrowUpRight className="w-4 h-4 text-slate-500 group-hover:text-cyan-400 group-hover:translate-x-0.5 group-hover:-translate-y-0.5 transition-all shrink-0 mt-1" />
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed line-clamp-2">{demo.description}</p>
                </div>

                <div className="flex flex-wrap gap-1.5 pt-1">
                  {demo.tags.map((tag) => (
                    <span
                      key={tag}
                      className="px-2 py-0.5 rounded bg-slate-900 border border-slate-800 text-[10px] font-mono text-slate-300"
                    >
                      {tag}
                    </span>
                  ))}
                </div>
              </div>
            </button>
          ))}
        </section>
      </main>
    </div>
  )
}
