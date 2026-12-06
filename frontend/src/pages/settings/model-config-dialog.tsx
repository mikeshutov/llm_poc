import { useEffect, useState } from "react"
import { Button } from "../../components/ui/button"
import { Dialog } from "../../components/ui/dialog"
import { FormActions } from "../../components/ui/form-actions"
import { conversationApi } from "../../api"
import { MODEL_OPTIONS, ModelPicker } from "./model-picker"

export function ModelConfigDialog({
  open,
  conversationId,
  onClose,
  onSave,
}: {
  open: boolean
  conversationId: string
  onClose: () => void
  onSave: (config: { provider?: string | null; model?: string | null; inherited: boolean }) => Promise<unknown>
}) {
  const [provider, setProvider] = useState("openai")
  const [model, setModel] = useState(MODEL_OPTIONS.openai[0])
  const [inherited, setInherited] = useState(true)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    if (!open || !conversationId) return
    conversationApi.modelConfig(conversationId).then((config) => {
      const nextProvider = config.provider ?? "openai"
      setProvider(nextProvider)
      setModel(config.model ?? MODEL_OPTIONS[nextProvider]?.[0] ?? MODEL_OPTIONS.openai[0])
      setInherited(config.inherited)
    })
  }, [open, conversationId])

  const save = async () => {
    setSaving(true)
    try {
      const saved = (await onSave({ provider, model, inherited: false })) as {
        provider?: string | null
        model?: string | null
        inherited: boolean
      }
      setInherited(saved.inherited)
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
        provider={provider}
        model={model}
        onProviderChange={(value) => {
          setProvider(value)
          setModel(MODEL_OPTIONS[value]?.[0] ?? "")
        }}
        onModelChange={setModel}
      />
      <p className="mt-3 text-xs text-marble-dim">
        {inherited ? "Using your saved default model." : "Using a conversation-specific model."}
      </p>
      <FormActions>
        <Button variant="outline" disabled={saving || inherited} onClick={reset}>
          Use my default
        </Button>
        <Button disabled={saving} onClick={save}>
          Save model
        </Button>
      </FormActions>
    </Dialog>
  )
}
