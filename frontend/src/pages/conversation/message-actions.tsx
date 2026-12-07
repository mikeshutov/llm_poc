import { RotateCcw, ThumbsDown, ThumbsUp } from "lucide-react"
import { Button } from "../../components/ui/button"
import { FEEDBACK_VALUE, type FeedbackValue } from "../../constants/domain-values"
import type { Message } from "../../types/domain"
import { RoundtripMetadata } from "./roundtrip-metadata"

type MessageActionsProps = {
  message: Message
  onSources: () => void
  onFeedback: (value: FeedbackValue) => void
  onReplay: () => void
}

export function MessageActions({ message, onSources, onFeedback, onReplay }: MessageActionsProps) {
  return (
    <div className="mt-4 flex flex-wrap items-center gap-2 text-xs text-marble-faint">
      {message.metadata ? <RoundtripMetadata metadata={message.metadata} /> : <span>Assistant</span>}
      <span className="text-marble-shadow">|</span>
      {message.sources?.length ? (
        <Button size="sm" variant="outline" onClick={onSources}>
          Sources ({message.sources.length})
        </Button>
      ) : null}
      <Button aria-label="Replay message" size="icon" variant="ghost" onClick={onReplay}>
        <RotateCcw size={14} />
      </Button>
      <Button
        aria-label="Thumbs up"
        className={message.feedback === FEEDBACK_VALUE.UP ? "bg-emerald-100 text-emerald-800" : ""}
        size="icon"
        variant="ghost"
        onClick={() => onFeedback(FEEDBACK_VALUE.UP)}
      >
        <ThumbsUp size={14} />
      </Button>
      <Button
        aria-label="Thumbs down"
        className={message.feedback === FEEDBACK_VALUE.DOWN ? "bg-red-100 text-red-800" : ""}
        size="icon"
        variant="ghost"
        onClick={() => onFeedback(FEEDBACK_VALUE.DOWN)}
      >
        <ThumbsDown size={14} />
      </Button>
    </div>
  )
}
