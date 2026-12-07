import { useState } from "react"
import { Button } from "../ui/button"
import { Card } from "../ui/card"
import { Dialog } from "../ui/dialog"
import { Field, fieldClassName } from "../ui/field"
import { FormActions } from "../ui/form-actions"
import { Tabs } from "../ui/tabs"
import type { UserProfile } from "../../types/domain"
import { MODEL_OPTIONS, ModelPicker } from "./model-picker"

export function ProfileDetailsDialog({
  open,
  profile,
  conversationCount,
  onClose,
  onSaveDefault,
}: {
  open: boolean
  profile: UserProfile
  conversationCount?: number
  onClose: () => void
  onSaveDefault: (provider: string | null, model: string | null) => Promise<void>
}) {
  const [tab, setTab] = useState("Identity")
  const [provider, setProvider] = useState(profile.defaultModelProvider ?? "openai")
  const [model, setModel] = useState(profile.defaultModel ?? MODEL_OPTIONS.openai[0])
  const [savingModel, setSavingModel] = useState(false)
  const [editing, setEditing] = useState(false)
  return (
    <Dialog open={open} title="Profile details" onClose={onClose}>
      <Tabs tabs={["Identity", "Model", "Tone", "Activity"]} active={tab} onChange={setTab} />
      {tab === "Identity" &&
        (editing ? (
          <div className="space-y-4">
            <Field label="Display name">
              <input className={fieldClassName} defaultValue={profile.displayName} />
            </Field>
            <Field label="First name">
              <input className={fieldClassName} defaultValue={profile.firstName} />
            </Field>
            <Field label="Last name">
              <input className={fieldClassName} defaultValue={profile.lastName} />
            </Field>
            <Field label="Email">
              <input className={fieldClassName} defaultValue={profile.email} />
            </Field>
            <FormActions>
              <Button variant="outline" onClick={() => setEditing(false)}>
                Cancel
              </Button>
              <Button onClick={() => setEditing(false)}>Save profile</Button>
            </FormActions>
          </div>
        ) : (
          <div className="space-y-3 text-sm">
            <p>
              <b>User ID:</b> {profile.userId}
            </p>
            <p>
              <b>Display name:</b> {profile.displayName}
            </p>
            <p>
              <b>Email:</b> {profile.email ?? "-"}
            </p>
            <Button onClick={() => setEditing(true)}>Edit profile</Button>
          </div>
        ))}
      {tab === "Tone" && (
        <div className="grid gap-3 sm:grid-cols-2">
          <ToneField label="Verbosity" value={profile.tone?.verbosity} />
          <ToneField label="Formality" value={profile.tone?.formality} />
          <ToneField label="Directness" value={profile.tone?.directness} />
          <ToneField label="Technical depth" value={profile.tone?.technicalDepth} />
        </div>
      )}
      {tab === "Model" && (
        <div className="space-y-4">
          <ModelPicker
            provider={provider}
            model={model}
            onProviderChange={(value) => {
              setProvider(value)
              setModel(MODEL_OPTIONS[value]?.[0] ?? "")
            }}
            onModelChange={setModel}
          />
          <FormActions>
            <Button
              variant="outline"
              disabled={savingModel}
              onClick={async () => {
                setSavingModel(true)
                try {
                  await onSaveDefault(null, null)
                  setProvider("openai")
                  setModel(MODEL_OPTIONS.openai[0])
                } finally {
                  setSavingModel(false)
                }
              }}
            >
              Reset to system default
            </Button>
            <Button
              disabled={savingModel}
              onClick={async () => {
                setSavingModel(true)
                try {
                  await onSaveDefault(provider, model)
                } finally {
                  setSavingModel(false)
                }
              }}
            >
              Save default
            </Button>
          </FormActions>
        </div>
      )}
      {tab === "Activity" && (
        <div className="grid grid-cols-2 gap-3">
          <Stat label="Conversations" value={(conversationCount ?? 0).toLocaleString()} />
          <Stat label="Attributes" value="0" />
        </div>
      )}
    </Dialog>
  )
}

function ToneField({ label, value }: { label: string; value?: string }) {
  return (
    <Field label={label}>
      <div className="rounded-md border border-charcoal-subtle-border bg-charcoal-surface px-3 py-2 text-sm text-marble">
        {value ? value.charAt(0).toUpperCase() + value.slice(1) : "Default"}
      </div>
    </Field>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <Card className="p-4">
      <div className="text-2xl font-semibold text-marble">{value}</div>
      <div className="mt-1 text-xs text-marble-dim">{label}</div>
    </Card>
  )
}
