import { useLayoutEffect, useRef, useState } from "react"
import { FileUp, Paperclip, Send, Settings2, X } from "lucide-react"
import { Button } from "../ui/button"
import { classNames } from "../../lib/utils"
import { RESPONSE_MODE, type ResponseMode } from "../../constants/domain-values"

type ConversationComposerProps = {
  disabled?: boolean
  processing?: boolean
  initialText?: string
  value?: string
  onChange?: (value: string) => void
  onSubmit: (text: string, file?: File, allowQuestions?: boolean) => void
  modelLabel?: string
  onOpenModelConfig?: () => void
  responseMode?: ResponseMode
  onResponseModeChange?: (mode: ResponseMode) => void
  allowQuestions?: boolean
  onAllowQuestionsChange?: (value: boolean) => void
}

export function ConversationComposer({
  disabled = false,
  processing = false,
  initialText = "",
  value,
  onChange,
  onSubmit,
  modelLabel,
  onOpenModelConfig,
  responseMode = RESPONSE_MODE.POLLING,
  onResponseModeChange,
  allowQuestions = false,
  onAllowQuestionsChange,
}: ConversationComposerProps) {
  const [text, setText] = useState(initialText)
  const [file, setFile] = useState<File | undefined>()
  const [dragActive, setDragActive] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const resizeTextarea = () => {
    const textarea = textareaRef.current
    if (!textarea) return
    textarea.style.height = "auto"
    textarea.style.height = `${Math.min(Math.max(textarea.scrollHeight, 40), 176)}px`
    textarea.style.overflowY = textarea.scrollHeight > 176 ? "auto" : "hidden"
  }

  useLayoutEffect(() => {
    resizeTextarea()
  }, [text, value])

  const submit = () => {
    if (text.trim() && (!disabled || processing)) {
      onSubmit(text.trim(), file, allowQuestions)
      if (!processing) {
        setText("")
        setFile(undefined)
        if (inputRef.current) inputRef.current.value = ""
      }
    }
  }
  return (
    <div
      data-testid="file-drop-zone"
      className={classNames(
        "rounded-xl border bg-marble p-2 text-charcoal shadow-sm transition-colors",
        dragActive ? "border-charcoal bg-marble-bright" : "border-marble-border",
      )}
      onDragEnter={(event) => {
        event.preventDefault()
        if (!disabled) setDragActive(true)
      }}
      onDragOver={(event) => {
        event.preventDefault()
        if (!disabled) setDragActive(true)
      }}
      onDragLeave={(event) => {
        event.preventDefault()
        setDragActive(false)
      }}
      onDrop={(event) => {
        event.preventDefault()
        setDragActive(false)
        if (!disabled) setFile(event.dataTransfer.files[0])
      }}
    >
      <textarea
        ref={textareaRef}
        aria-label="Ask the assistant"
        className={classNames(
          "max-h-44 min-h-10 w-full resize-none overflow-hidden rounded-md bg-transparent px-3 py-2 text-sm outline-none placeholder:text-marble-placeholder transition-colors",
          dragActive && "bg-marble-bright/40",
        )}
        rows={1}
        disabled={disabled && !processing}
        placeholder={
          processing
            ? "Describe how you want to steer the current request…"
            : "What are you looking for or trying to learn about?"
        }
        value={value ?? text}
        onChange={(event) => {
          setText(event.target.value)
          onChange?.(event.target.value)
          resizeTextarea()
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault()
            submit()
          }
        }}
      />
      {file && (
        <div className="mx-3 mb-2 flex items-center gap-2 rounded-md bg-marble-raised px-2 py-1.5 text-xs">
          <FileUp size={14} /> <span className="truncate">{file.name}</span>
          <Button
            aria-label="Remove attachment"
            className="ml-auto h-6 w-6"
            size="icon"
            variant="ghost"
            onClick={() => setFile(undefined)}
          >
            <X size={14} />
          </Button>
        </div>
      )}
      <div className="flex items-center justify-between border-t border-marble-border px-2 pt-2">
        <div>
          <input ref={inputRef} className="hidden" type="file" onChange={(event) => setFile(event.target.files?.[0])} />
          <Button aria-label="Attach file" size="icon" variant="ghost" onClick={() => inputRef.current?.click()}>
            <Paperclip size={16} />
          </Button>
        </div>
        <div className="flex items-center gap-1">
          {onAllowQuestionsChange && (
            <label className="inline-flex h-9 items-center gap-1.5 rounded-full border border-marble-border bg-marble-raised px-3 text-xs text-marble-text">
              <input
                type="checkbox"
                checked={allowQuestions}
                disabled={disabled}
                onChange={(event) => onAllowQuestionsChange(event.target.checked)}
              />
              Allow questions
            </label>
          )}
          {onResponseModeChange && (
            <label className="sr-only" htmlFor="response-mode">
              Response mode
            </label>
          )}
          {onResponseModeChange && (
            <select
              id="response-mode"
              aria-label="Response mode"
              value={responseMode}
              disabled={disabled}
              onChange={(event) => onResponseModeChange(event.target.value as ResponseMode)}
              className="h-9 rounded-full border border-marble-border bg-marble-raised px-3 text-xs text-marble-text outline-none transition-colors hover:bg-marble-surface focus-visible:ring-2 focus-visible:ring-charcoal"
            >
              <option value={RESPONSE_MODE.POLLING}>Polling</option>
              <option value={RESPONSE_MODE.SSE}>Live (SSE)</option>
            </select>
          )}
          {onOpenModelConfig && (
            <Button
              aria-label="Change conversation model"
              title={`Model: ${modelLabel ?? "Unknown"}`}
              size="sm"
              variant="ghost"
              className="rounded-full border border-marble-border bg-marble-raised px-3 text-marble-text hover:bg-marble-surface hover:text-marble-text"
              onClick={onOpenModelConfig}
            >
              <Settings2 size={14} />
              <span className="ml-1 max-w-40 truncate">{modelLabel ?? "Model"}</span>
            </Button>
          )}
          <Button disabled={!(value ?? text).trim() || (disabled && !processing)} size="sm" onClick={submit}>
            {processing ? "Steer" : "Send"}
            <Send size={14} />
          </Button>
        </div>
      </div>
    </div>
  )
}
