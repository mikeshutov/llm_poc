import { useState } from "react"
import { Button } from "../../components/ui/button"
import { Dialog } from "../../components/ui/dialog"
import { Field, fieldClassName, selectClassName } from "../../components/ui/field"
import { FormActions } from "../../components/ui/form-actions"
import { Tabs } from "../../components/ui/tabs"

export function ModelConfigDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [tab, setTab] = useState("Main Agent")
  return (
    <Dialog
      open={open}
      title="Conversation model config"
      description="Choose the models used for this conversation."
      onClose={onClose}
    >
      <Tabs tabs={["Main Agent", "Profile Agent", "Shared"]} active={tab} onChange={setTab} />
      <div className="space-y-4">
        <Field label="Provider">
          <select className={selectClassName}>
            <option>OpenAI</option>
            <option>Anthropic</option>
            <option>Google</option>
          </select>
        </Field>
        <Field label="Model">
          <select className={selectClassName}>
            <option>Default model</option>
            <option>Fast model</option>
            <option>Reasoning model</option>
          </select>
        </Field>
        <Field label="Temperature">
          <input className={fieldClassName} type="number" min="0" max="2" step="0.1" defaultValue="0.7" />
        </Field>
        <FormActions>
          <Button variant="outline" onClick={onClose}>
            Reset
          </Button>
          <Button onClick={onClose}>Save config</Button>
        </FormActions>
      </div>
    </Dialog>
  )
}
