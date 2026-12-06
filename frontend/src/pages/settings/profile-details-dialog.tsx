import { useState } from "react"
import { Button } from "../../components/ui/button"
import { Card } from "../../components/card/card"
import { Dialog } from "../../components/ui/dialog"
import { Field, fieldClassName, selectClassName } from "../../components/ui/field"
import { FormActions } from "../../components/ui/form-actions"
import { Tabs } from "../../components/ui/tabs"
import type { UserProfile } from "../../types/domain"
import { MODEL_OPTIONS, ModelPicker } from "./model-picker"

export function ProfileDetailsDialog({
  open,
  profile,
  onClose,
  onSaveDefault,
}: {
  open: boolean
  profile: UserProfile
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
          <ToneField label="Verbosity" value={profile.tone?.verbosity} options={["concise", "balanced", "detailed"]} />
          <ToneField label="Formality" value={profile.tone?.formality} options={["casual", "neutral", "formal"]} />
          <ToneField label="Directness" value={profile.tone?.directness} options={["low", "medium", "high"]} />
          <ToneField label="Technical depth" value={profile.tone?.technicalDepth} options={["low", "medium", "high"]} />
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
          <Stat label="Conversations" value="3" />
          <Stat label="Attributes" value="0" />
        </div>
      )}
    </Dialog>
  )
}

function ToneField({ label, value, options }: { label: string; value?: string; options: string[] }) {
  return (
    <Field label={label}>
      <select className={selectClassName} disabled value={value ?? "default"}>
        <option value="default">Default</option>
        {options.map((option) => (
          <option key={option} value={option}>
            {option.charAt(0).toUpperCase() + option.slice(1)}
          </option>
        ))}
      </select>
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
