import { useEffect, useLayoutEffect, useRef } from "react"
import { ThinkingBubble } from "../components/ui/thinking-bubble"
import { QUESTION_STATUS, type FeedbackValue, type ResponseMode } from "../constants/domain-values"
import { ConversationComposer } from "../components/conversation/conversation-composer"
import { MessageList } from "../components/conversation/message-list"
import { PendingQuestions } from "../components/conversation/pending-questions"
import type { Question } from "../api/turns"
import type { Conversation } from "../types/domain"

type ConversationPageProps = {
  conversation: Conversation
  onSend: (text: string, file?: File, allowQuestions?: boolean) => void
  onFeedback: (messageId: string, value: FeedbackValue) => void
  onReplay: (messageId: string) => void
  modelLabel?: string
  onOpenModelConfig?: () => void
  responseMode?: ResponseMode
  onResponseModeChange?: (mode: ResponseMode) => void
  onLoadPrevious: () => void
  loadingPrevious?: boolean
  busy?: boolean
  progressStatus?: string
  pendingQuestions?: Question[]
  onAnswerQuestion: (questionId: string, answer: string) => Promise<void>
  allowQuestions?: boolean
  onAllowQuestionsChange?: (value: boolean) => void
}

export function ConversationPage({
  conversation,
  onSend,
  onFeedback,
  onReplay,
  modelLabel,
  onOpenModelConfig,
  responseMode,
  onResponseModeChange,
  onLoadPrevious,
  loadingPrevious = false,
  busy = false,
  progressStatus,
  pendingQuestions = [],
  onAnswerQuestion,
  allowQuestions = false,
  onAllowQuestionsChange,
}: ConversationPageProps) {
  const scrollRef = useRef<HTMLDivElement>(null)
  const previousScrollHeight = useRef<number | null>(null)
  const previousConversationId = useRef(conversation.id)
  const initializedScroll = useRef(false)
  const previousMessageCount = useRef(0)

  useEffect(() => {
    if (busy && scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight
  }, [busy])

  useLayoutEffect(() => {
    const element = scrollRef.current
    if (!element) return

    if (previousScrollHeight.current !== null) {
      element.scrollTop += element.scrollHeight - previousScrollHeight.current
      previousScrollHeight.current = null
    } else if (
      !initializedScroll.current ||
      previousConversationId.current !== conversation.id ||
      (previousMessageCount.current === 0 && conversation.messages.length > 0)
    ) {
      element.scrollTop = element.scrollHeight
      initializedScroll.current = true
      previousConversationId.current = conversation.id
    } else if (conversation.messages.length > previousMessageCount.current && !loadingPrevious) {
      element.scrollTop = element.scrollHeight
    }
    previousMessageCount.current = conversation.messages.length
  }, [conversation.id, conversation.messages.length, loadingPrevious])

  const handleScroll = () => {
    const element = scrollRef.current
    if (!element || loadingPrevious || element.scrollTop > 48) return
    previousScrollHeight.current = element.scrollHeight
    onLoadPrevious()
  }

  const questionsRequireAnswer = pendingQuestions.some((question) => question.status === QUESTION_STATUS.PENDING)

  return (
    <section className="flex h-[calc(100vh-4rem)] min-h-0 w-full flex-col px-5 pb-2 sm:px-10">
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        className="scrollbar-themed -mx-5 min-h-0 flex-1 overflow-y-auto pl-5 pr-1 sm:-mx-10 sm:pl-10"
      >
        <div className="mx-auto flex min-h-full w-full max-w-5xl flex-col">
          {loadingPrevious && (
            <div className="pb-3 text-center text-xs text-marble-faint">Loading earlier messages…</div>
          )}
          {conversation.messages.length ? (
            <>
              <MessageList messages={conversation.messages} onFeedback={onFeedback} onReplay={onReplay} />
            </>
          ) : (
            <div className="flex flex-1 items-center justify-center text-center text-sm text-marble-dim">
              Type anything into the text area below to search or do something.
            </div>
          )}
          <ThinkingBubble visible={busy} status={progressStatus} />
        </div>
      </div>
      <div className="composer-dock relative z-10 -mx-5 shrink-0 px-5 pt-2 sm:-mx-10 sm:px-10">
        <div className="absolute inset-x-5 bottom-full z-20 pb-2 sm:inset-x-10">
          <div className="mx-auto w-full max-w-4xl">
            <PendingQuestions questions={pendingQuestions} onAnswer={onAnswerQuestion} />
          </div>
        </div>
        <div className="mx-auto w-full max-w-4xl">
          <ConversationComposer
            disabled={busy || questionsRequireAnswer}
            processing={busy}
            onSubmit={(text, file, questionsAllowed) => {
              onSend(text, file, questionsAllowed)
            }}
            modelLabel={modelLabel}
            onOpenModelConfig={onOpenModelConfig}
            responseMode={responseMode}
            onResponseModeChange={onResponseModeChange}
            allowQuestions={allowQuestions}
            onAllowQuestionsChange={onAllowQuestionsChange}
          />
        </div>
      </div>
    </section>
  )
}
