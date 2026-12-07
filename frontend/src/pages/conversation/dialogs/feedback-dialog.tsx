import { useState } from "react"
import { Button } from "../../../components/ui/button"
import { Dialog } from "../../../components/ui/dialog"
import { Field, fieldClassName, selectClassName } from "../../../components/ui/field"
import { FormActions } from "../../../components/ui/form-actions"
import { FEEDBACK_VALUE, type FeedbackValue } from "../../../constants/domain-values"

type FeedbackState = { messageId: string; value: FeedbackValue }

export function FeedbackDialog({
  feedback,
  onClose,
  onSave,
}: {
  feedback: FeedbackState | null
  onClose: () => void
  onSave: (value: FeedbackValue) => void
}) {
  return (
    <Dialog
      open={feedback !== null}
      title="Message feedback"
      description="Tell us what worked well or what was missing."
      onClose={onClose}
    >
      <FeedbackForm initialValue={feedback?.value ?? FEEDBACK_VALUE.UP} onCancel={onClose} onSave={onSave} />
    </Dialog>
  )
}

function FeedbackForm({
  initialValue,
  onCancel,
  onSave,
}: {
  initialValue: FeedbackValue
  onCancel: () => void
  onSave: (value: FeedbackValue) => void
}) {
  const [value, setValue] = useState(initialValue)
  return (
    <div className="space-y-4">
      <Field label="Met expectation">
        <select
          className={selectClassName}
          value={value}
          onChange={(event) => setValue(event.target.value as FeedbackValue)}
        >
          <option value={FEEDBACK_VALUE.UP}>Yes</option>
          <option value={FEEDBACK_VALUE.DOWN}>No</option>
        </select>
      </Field>
      <Field label="Reason">
        <textarea className={fieldClassName} rows={3} placeholder="Optional: tell us why." />
      </Field>
      <Field label="Expected answer">
        <textarea className={fieldClassName} rows={3} placeholder="Optional: what answer were you expecting?" />
      </Field>
      <FormActions>
        <Button variant="outline" onClick={onCancel}>
          Cancel
        </Button>
        <Button onClick={() => onSave(value)}>Save feedback</Button>
      </FormActions>
    </div>
  )
}
