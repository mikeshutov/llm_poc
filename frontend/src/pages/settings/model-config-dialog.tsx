import { useState } from "react"
import { Button } from "../../components/ui/button"
import { Dialog } from "../../components/ui/dialog"
import { FormActions } from "../../components/ui/form-actions"
import { MODEL_OPTIONS, ModelPicker } from "./model-picker"
import type { components } from "../../api/generated"

export function ModelConfigDialog({
  open,
  config,
  onClose,
  onSave,
}: {
  open: boolean
  config?: components["schemas"]["ModelConfig"]
  onClose: () => void
  onSave: (config: { provider?: string | null; model?: string | null; inherited: boolean }) => Promise<unknown>
}) {
  const [provider, setProvider] = useState("openai")
  const [model, setModel] = useState(MODEL_OPTIONS.openai[0])
  const [inherited, setInherited] = useState(true)
  const [saving, setSaving] = useState(false)
  const [editing, setEditing] = useState(false)

  const configuredProvider = editing ? provider : (config?.provider ?? provider)
  const configuredModel = editing ? model : (config?.model ?? model)
  const configuredInherited = editing ? inherited : (config?.inherited ?? inherited)

  const save = async () => {
    setSaving(true)
    try {
      const saved = (await onSave({ provider: configuredProvider, model: configuredModel, inherited: false })) as {
        provider?: string | null
        model?: string | null
        inherited: boolean
      }
      setInherited(saved.inherited)
      setEditing(false)
      onClose()
    } finally {
      setSaving(false)
    }
  }

  const reset = async () => {
    setSaving(true)
    try {
      const saved = (await onSave({ provider: null, model: null, inherited: true })) as {
        provider?: string | null
        model?: string | null
        inherited: boolean
      }
      setProvider(saved.provider ?? "openai")
      setModel(saved.model ?? MODEL_OPTIONS.openai[0])
      setInherited(true)
      setEditing(false)
    } finally {
      setSaving(false)
    }
  }

  return (
    <Dialog
      open={open}
      title="Conversation model"
      description="Choose the model used for future messages in this conversation."
      onClose={onClose}
    >
      <ModelPicker
        provider={configuredProvider}
        model={configuredModel}
        onProviderChange={(value) => {
          setEditing(true)
          setProvider(value)
          setModel(MODEL_OPTIONS[value]?.[0] ?? "")
        }}
        onModelChange={(value) => {
          setEditing(true)
          setModel(value)
        }}
      />
      <p className="mt-3 text-xs text-marble-dim">
        {configuredInherited ? "Using your saved default model." : "Using a conversation-specific model."}
      </p>
      <FormActions>
        <Button variant="outline" disabled={saving || configuredInherited} onClick={reset}>
          Use my default
        </Button>
        <Button disabled={saving} onClick={save}>
          Save model
        </Button>
      </FormActions>
    </Dialog>
  )
}
