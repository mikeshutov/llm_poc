import { useState } from "react"
import { Button } from "../ui/button"
import { QUESTION_STATUS } from "../../constants/domain-values"
import type { Question } from "../../api/turns"

const OTHER_CHOICE = "Other"

type PendingQuestionsProps = {
  questions: Question[]
  onAnswer: (questionId: string, answer: string) => Promise<void>
}

export function PendingQuestions({ questions, onAnswer }: PendingQuestionsProps) {
  const pendingQuestions = questions.filter((question) => question.status === QUESTION_STATUS.PENDING)
  const pendingQuestion = pendingQuestions[0]
  const answeredCount = questions.filter((question) => question.status !== QUESTION_STATUS.PENDING).length
  if (!pendingQuestion) return null

  const handleAnswer = async (questionId: string, answer: string) => {
    await onAnswer(questionId, answer)
  }

  return (
    <section
      aria-label="Questions from the assistant"
      className="w-full rounded-2xl border border-charcoal-subtle-border bg-charcoal-surface px-4 py-3 text-sm text-marble shadow-xl shadow-black/20"
    >
      <div className="mb-3 flex items-center justify-between gap-3">
        <div className="text-[11px] font-semibold uppercase tracking-[0.14em] text-marble-dim">
          Questions and/or clarifications needed
        </div>
        {questions.length > 1 && (
          <div className="text-xs text-marble-faint">
            {answeredCount + 1} of {questions.length}
          </div>
        )}
      </div>
      <QuestionAnswerField key={pendingQuestion.question_id} question={pendingQuestion} onAnswer={handleAnswer} />
    </section>
  )
}

function QuestionAnswerField({
  question,
  onAnswer,
}: {
  question: Question
  onAnswer: PendingQuestionsProps["onAnswer"]
}) {
  const [answer, setAnswer] = useState("")
  const [selectedChoice, setSelectedChoice] = useState("")
  const [submitting, setSubmitting] = useState(false)

  if (question.status !== QUESTION_STATUS.PENDING) return null

  const submit = async () => {
    if (!answer.trim() || submitting) return
    setSubmitting(true)
    try {
      await onAnswer(question.question_id, answer.trim())
    } finally {
      setSubmitting(false)
    }
  }

  const submitButton = (
    <Button type="submit" disabled={!answer.trim() || submitting} size="sm" className="shrink-0">
      {submitting ? "Submitting..." : "Submit answer"}
    </Button>
  )

  return (
    <form
      className="space-y-2"
      onSubmit={(event) => {
        event.preventDefault()
        void submit()
      }}
    >
      <p>{question.question}</p>
      {question.choices?.length ? (
        <div className="flex items-start gap-2">
          <div className="min-w-0 flex-1 space-y-2">
            <select
              aria-label={`Answer: ${question.question}`}
              className="h-9 w-full rounded-md border border-marble-border bg-marble-raised px-3 text-sm text-marble-text"
              disabled={submitting}
              value={selectedChoice}
              onChange={(event) => {
                setSelectedChoice(event.target.value)
                if (!isOtherChoice(event.target.value)) setAnswer(event.target.value)
                else setAnswer("")
              }}
            >
              <option value="">Select an answer</option>
              {question.choices.map((choice) => (
                <option key={choice} value={choice}>
                  {choice}
                </option>
              ))}
              {question.allow_other && !question.choices.some(isOtherChoice) && (
                <option value={OTHER_CHOICE}>{OTHER_CHOICE}</option>
              )}
            </select>
            {question.allow_other && isOtherChoice(selectedChoice) && (
              <input
                aria-label={`Other answer: ${question.question}`}
                className="h-9 w-full rounded-md border border-marble-border bg-marble-raised px-3 text-sm text-marble-text"
                disabled={submitting}
                placeholder="Type your answer"
                value={answer}
                onChange={(event) => setAnswer(event.target.value)}
              />
            )}
          </div>
          {submitButton}
        </div>
      ) : (
        <input
          aria-label={`Answer: ${question.question}`}
          className="mt-2 h-9 w-full rounded-md border border-marble-border bg-marble-raised px-3 text-sm text-marble-text"
          disabled={submitting}
          value={answer}
          onChange={(event) => setAnswer(event.target.value)}
        />
      )}
      {!question.choices?.length && submitButton}
    </form>
  )
}

function isOtherChoice(choice: string) {
  return choice.trim().toLowerCase() === OTHER_CHOICE.toLowerCase()
}
