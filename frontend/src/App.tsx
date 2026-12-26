import { useEffect, useState } from 'react'
import { AlertCircle, Loader2, RefreshCw } from 'lucide-react'
import { fetchDemos, fetchHealth } from './api/client'
import { DemoWorkbenchPage } from './pages/DemoWorkbenchPage'
import { GalleryPage } from './pages/GalleryPage'
import type { DemoMetadata, HealthInfo } from './types/cv'

function parseDemoIdFromPath(pathname: string): string | null {
  const m = pathname.match(/^\/demo\/([^/]+)\/?$/)
  return m ? decodeURIComponent(m[1]) : null
}

export default function App() {
  const [demos, setDemos] = useState<DemoMetadata[]>([])
  const [health, setHealth] = useState<HealthInfo | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [activeDemoId, setActiveDemoId] = useState<string | null>(() =>
    parseDemoIdFromPath(window.location.pathname)
  )

  const loadBootstrap = async () => {
    setLoading(true)
    setError(null)
    try {
      const [demoList, healthData] = await Promise.all([fetchDemos(), fetchHealth()])
      setDemos(demoList)
      setHealth(healthData)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void loadBootstrap()
  }, [])

  useEffect(() => {
    const onPop = () => setActiveDemoId(parseDemoIdFromPath(window.location.pathname))
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  const navigateToDemo = (demoId: string) => {
    window.history.pushState({}, '', `/demo/${encodeURIComponent(demoId)}`)
    setActiveDemoId(demoId)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const navigateHome = () => {
    window.history.pushState({}, '', '/')
    setActiveDemoId(null)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  if (loading) {
    return (
      <div className="min-h-screen bg-[#090d16] flex flex-col items-center justify-center gap-3 text-slate-300">
        <Loader2 className="w-8 h-8 animate-spin text-cyan-400" />
        <div className="text-xs font-mono text-slate-400">正在连接 VisionLab 视觉算法引擎...</div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="min-h-screen bg-[#090d16] flex items-center justify-center p-6">
        <div className="max-w-md w-full rounded-2xl bg-[#0e1525] border border-rose-500/40 p-6 space-y-4 text-center">
          <AlertCircle className="w-10 h-10 text-rose-400 mx-auto" />
          <div className="space-y-1">
            <h2 className="text-base font-semibold text-white">无法连接到 VisionLab 后端服务</h2>
            <p className="text-xs text-slate-400 font-mono">{error}</p>
          </div>
          <button
            type="button"
            onClick={() => void loadBootstrap()}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-semibold"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            重试连接
          </button>
        </div>
      </div>
    )
  }

  const activeDemo = activeDemoId ? demos.find((d) => d.id === activeDemoId) : null

  if (activeDemo) {
    return (
      <DemoWorkbenchPage
        demo={activeDemo}
        allDemos={demos}
        onBack={navigateHome}
        onSelectDemo={navigateToDemo}
      />
    )
  }

  return <GalleryPage demos={demos} health={health} onSelectDemo={navigateToDemo} />
}
