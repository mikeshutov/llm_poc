import type { Question } from "../../api/turns"

type PendingQuestionsProps = {
  questions: Question[]
}

export function PendingQuestions({ questions }: PendingQuestionsProps) {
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
        {questions.map((item) => (
          <div key={item.question_id}>
            <p>{item.question}</p>
            {item.choices?.length ? (
              <p className="mt-1 text-xs text-marble-faint">Choices: {item.choices.join(", ")}</p>
            ) : null}
          </div>
        ))}
      </div>
    </section>
  )
}
