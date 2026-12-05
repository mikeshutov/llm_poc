import { useState } from "react"
import { Button } from "../../components/ui/button"
import { Card } from "../../components/card/card"
import { Dialog } from "../../components/ui/dialog"
import { Field, fieldClassName } from "../../components/ui/field"
import { FormActions } from "../../components/ui/form-actions"
import { Tabs } from "../../components/ui/tabs"
import type { UserProfile } from "../../types/domain"

export function ProfileDetailsDialog({
  open,
  profile,
  onClose,
}: {
  open: boolean
  profile: UserProfile
  onClose: () => void
}) {
  const [tab, setTab] = useState("Identity")
  const [editing, setEditing] = useState(false)
  return (
    <Dialog open={open} title="Profile details" onClose={onClose}>
      <Tabs tabs={["Identity", "Tone", "Activity"]} active={tab} onChange={setTab} />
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
          {["Verbosity", "Formality", "Directness", "Technical depth"].map((label) => (
            <Field key={label} label={label}>
              <select className={fieldClassName}>
                <option>Default</option>
                <option>Low</option>
                <option>High</option>
              </select>
            </Field>
          ))}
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

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <Card className="p-4">
      <div className="text-2xl font-semibold text-[#f4f1e9]">{value}</div>
      <div className="mt-1 text-xs text-[#aaa79e]">{label}</div>
    </Card>
  )
}
