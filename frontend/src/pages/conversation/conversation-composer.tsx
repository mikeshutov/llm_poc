import { useRef, useState } from "react"
import { FileUp, Paperclip, Send, X } from "lucide-react"
import { Button } from "../../components/ui/button"

type ConversationComposerProps = {
  disabled?: boolean
  initialText?: string
  value?: string
  onChange?: (value: string) => void
  onSubmit: (text: string, file?: File) => void
}

export function ConversationComposer({
  disabled = false,
  initialText = "",
  value,
  onChange,
  onSubmit,
}: ConversationComposerProps) {
  const [text, setText] = useState(initialText)
  const [file, setFile] = useState<File | undefined>()
  const inputRef = useRef<HTMLInputElement>(null)
  const submit = () => {
    if (text.trim() && !disabled) {
      onSubmit(text.trim(), file)
      setText("")
      setFile(undefined)
      if (inputRef.current) inputRef.current.value = ""
    }
  }
  return (
    <div className="rounded-xl border border-marble-border bg-marble p-2 text-charcoal shadow-sm">
      <textarea
        aria-label="Ask the assistant"
        className="min-h-16 w-full resize-none bg-transparent px-3 py-2 text-sm outline-none placeholder:text-marble-placeholder"
        disabled={disabled}
        placeholder="What are you looking for or trying to learn about?"
        value={value ?? text}
        onChange={(event) => {
          setText(event.target.value)
          onChange?.(event.target.value)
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
          <button aria-label="Remove attachment" className="ml-auto" onClick={() => setFile(undefined)}>
            <X size={14} />
          </button>
        </div>
      )}
      <div className="flex items-center justify-between border-t border-marble-border px-2 pt-2">
        <div>
          <input ref={inputRef} className="hidden" type="file" onChange={(event) => setFile(event.target.files?.[0])} />
          <Button aria-label="Attach file" size="icon" variant="ghost" onClick={() => inputRef.current?.click()}>
            <Paperclip size={16} />
          </Button>
        </div>
        <Button disabled={!(value ?? text).trim() || disabled} size="sm" onClick={submit}>
          {disabled ? "Thinkingâ€¦" : "Send"}
          <Send size={14} />
        </Button>
      </div>
    </div>
  )
}
