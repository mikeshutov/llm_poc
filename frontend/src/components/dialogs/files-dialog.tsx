import { FileText, Trash2, Upload } from "lucide-react"
import { useRef, useState } from "react"
import { Button } from "../ui/button"
import { Dialog } from "../ui/dialog"
import type { components } from "../../api/generated"

type FileAsset = components["schemas"]["Asset"]

type FilesDialogProps = {
  open: boolean
  files: FileAsset[]
  onUpload: (file: File) => Promise<void>
  onDelete: (assetId: string) => Promise<void>
  onClose: () => void
}

export function FilesDialog({ open, files, onUpload, onDelete, onClose }: FilesDialogProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const upload = async (file: File | undefined) => {
    if (!file || uploading) return
    setUploading(true)
    setError(null)
    try {
      await onUpload(file)
    } catch {
      setError("The file could not be uploaded.")
    } finally {
      setUploading(false)
      if (inputRef.current) inputRef.current.value = ""
    }
  }

  return (
    <Dialog
      open={open}
      title="Files"
      description="Upload files once and use them in later prompts. Files are split and indexed for search."
      onClose={onClose}
    >
      <div className="space-y-4">
        <input
          ref={inputRef}
          className="hidden"
          type="file"
          onChange={(event) => void upload(event.target.files?.[0])}
        />
        <Button disabled={uploading} onClick={() => inputRef.current?.click()}>
          <Upload size={15} />
          {uploading ? "Uploading…" : "Upload file"}
        </Button>
        {error && <p className="text-sm text-red-300">{error}</p>}
        {files.length === 0 ? (
          <p className="text-sm text-marble-dim">No files uploaded yet.</p>
        ) : (
          <div className="divide-y divide-charcoal-border rounded-lg border border-charcoal-border">
            {files.map((file) => (
              <div key={file.asset_id} className="flex items-center gap-3 px-3 py-2.5">
                <FileText className="shrink-0 text-marble-dim" size={17} />
                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm">{file.filename}</div>
                  <div className="text-xs text-marble-dim">
                    {formatFileSize(file.size_bytes)} · {file.status}
                  </div>
                </div>
                <Button
                  aria-label={`Delete ${file.filename}`}
                  disabled={uploading}
                  size="icon"
                  variant="ghost"
                  onClick={() => void onDelete(file.asset_id)}
                >
                  <Trash2 size={15} />
                </Button>
              </div>
            ))}
          </div>
        )}
      </div>
    </Dialog>
  )
}

function formatFileSize(size: number | null | undefined) {
  if (size == null) return "Size unavailable"
  if (size < 1024) return `${size} B`
  if (size < 1024 * 1024) return `${Math.round(size / 1024)} KB`
  return `${(size / (1024 * 1024)).toFixed(1)} MB`
}
