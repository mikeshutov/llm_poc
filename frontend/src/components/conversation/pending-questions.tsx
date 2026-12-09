import { useState } from "react"
import { Button } from "../ui/button"
import { QUESTION_STATUS } from "../../constants/domain-values"
import type { Question } from "../../api/turns"

type PendingQuestionsProps = {
  questions: Question[]
  onAnswer: (questionId: string, answer: string) => Promise<void>
}

export function PendingQuestions({ questions, onAnswer }: PendingQuestionsProps) {
  if (!questions.length) return null

  return (
    <section
      aria-label="Questions from the assistant"
      className="mb-4 max-w-4xl rounded-2xl border border-charcoal-subtle-border bg-charcoal-surface px-4 py-3 text-sm text-marble"
    >
      <div className="mb-2 text-[11px] font-semibold uppercase tracking-[0.14em] text-marble-dim">
        The assistant needs more information
      </div>
      <div className="space-y-3">
        {questions.map((question) => (
          <QuestionAnswerField key={question.question_id} question={question} onAnswer={onAnswer} />
        ))}
      </div>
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

  return (
    <div>
      <p>{question.question}</p>
      {question.choices?.length ? (
        <select
          aria-label={`Answer: ${question.question}`}
          className="mt-2 h-9 rounded-md border border-marble-border bg-marble-raised px-3 text-sm text-marble-text"
          disabled={submitting}
          value={answer}
          onChange={(event) => setAnswer(event.target.value)}
        >
          <option value="">Select an answer</option>
          {question.choices.map((choice) => (
            <option key={choice} value={choice}>
              {choice}
            </option>
          ))}
        </select>
      ) : (
        <input
          aria-label={`Answer: ${question.question}`}
          className="mt-2 h-9 w-full rounded-md border border-marble-border bg-marble-raised px-3 text-sm text-marble-text"
          disabled={submitting}
          value={answer}
          onChange={(event) => setAnswer(event.target.value)}
        />
      )}
      <Button className="mt-2" disabled={!answer.trim() || submitting} size="sm" onClick={submit}>
        {submitting ? "Submitting..." : "Submit answer"}
      </Button>
    </div>
  )
}
