import React, { useRef } from 'react'
import { Image as ImageIcon, Upload } from 'lucide-react'
import type { SampleItem } from '../types/cv'

interface ImageUploaderProps {
  samples: SampleItem[]
  selectedSampleId: string | null
  dualInput: boolean
  customFile1Name?: string | null
  customFile2Name?: string | null
  onSelectSample: (sampleId: string) => void
  onUploadFile1: (file: File) => void
  onUploadFile2?: (file: File) => void
}

export const ImageUploader: React.FC<ImageUploaderProps> = ({
  samples,
  selectedSampleId,
  dualInput,
  customFile1Name,
  customFile2Name,
  onSelectSample,
  onUploadFile1,
  onUploadFile2,
}) => {
  const input1Ref = useRef<HTMLInputElement>(null)
  const input2Ref = useRef<HTMLInputElement>(null)

  return (
    <div className="rounded-xl bg-[#0e1525] border border-slate-800/90 p-4 space-y-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 text-xs font-semibold text-slate-200 uppercase tracking-wider">
          <ImageIcon className="w-3.5 h-3.5 text-cyan-400" />
          <span>测试样本 / 自定义上传</span>
        </div>
        <span className="text-[10px] font-mono text-slate-400">支持“踢馆”自传图</span>
      </div>

      {/* Built-in samples */}
      {samples.length > 0 && (
        <div className="space-y-1.5">
          {samples.map((s) => {
            const active = selectedSampleId === s.id && !customFile1Name
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => onSelectSample(s.id)}
                className={`w-full flex items-center gap-2.5 p-2 rounded-lg border text-left transition-all ${
                  active
                    ? 'border-cyan-400/80 bg-cyan-950/30'
                    : 'border-slate-800 bg-slate-900/60 hover:border-slate-600'
                }`}
              >
                <img
                  src={s.image_url}
                  alt={s.label}
                  className="w-12 h-9 rounded object-cover bg-slate-950 shrink-0 border border-slate-800"
                />
                <div className="min-w-0 flex-1">
                  <div className={`text-xs font-medium truncate ${active ? 'text-cyan-200' : 'text-slate-200'}`}>
                    {s.label}
                  </div>
                  <div className="text-[10px] text-slate-400 truncate">{s.description}</div>
                </div>
              </button>
            )
          })}
        </div>
      )}

      {/* Upload buttons */}
      <div className={`grid gap-2 ${dualInput ? 'grid-cols-2' : 'grid-cols-1'}`}>
        <input
          ref={input1Ref}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0]
            if (f) onUploadFile1(f)
            e.target.value = ''
          }}
        />
        <button
          type="button"
          onClick={() => input1Ref.current?.click()}
          className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg border border-dashed border-slate-700 hover:border-cyan-400/70 bg-slate-900/50 hover:bg-cyan-950/20 text-xs text-slate-300 transition-colors"
        >
          <Upload className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
          <span className="truncate">
            {customFile1Name ? customFile1Name : dualInput ? '上传图 A (模板/左)' : '上传本地图片实测'}
          </span>
        </button>

        {dualInput && onUploadFile2 && (
          <>
            <input
              ref={input2Ref}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0]
                if (f) onUploadFile2(f)
                e.target.value = ''
              }}
            />
            <button
              type="button"
              onClick={() => input2Ref.current?.click()}
              className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg border border-dashed border-slate-700 hover:border-cyan-400/70 bg-slate-900/50 hover:bg-cyan-950/20 text-xs text-slate-300 transition-colors"
            >
              <Upload className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
              <span className="truncate">
                {customFile2Name ? customFile2Name : '上传图 B (待测/右)'}
              </span>
            </button>
          </>
        )}
      </div>
    </div>
  )
}
