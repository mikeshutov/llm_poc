import { useState } from "react"
import { Button } from "../../components/ui/button"
import { Dialog } from "../../components/ui/dialog"
import { Field, fieldClassName } from "../../components/ui/field"
import { FormActions } from "../../components/ui/form-actions"
import type { UserProfile } from "../../types/domain"

export function NewUserDialog({
  open,
  onClose,
  onCreate,
}: {
  open: boolean
  onClose: () => void
  onCreate: (profile: UserProfile) => void
}) {
  const [displayName, setDisplayName] = useState("")
  const [firstName, setFirstName] = useState("")
  const [lastName, setLastName] = useState("")
  return (
    <Dialog open={open} title="New user" description="Create a profile for a new user context." onClose={onClose}>
      <div className="space-y-4">
        <Field label="Display name (optional)">
          <input
            className={fieldClassName}
            placeholder="New user"
            value={displayName}
            onChange={(event) => setDisplayName(event.target.value)}
          />
        </Field>
        <Field label="First name (optional)">
          <input className={fieldClassName} value={firstName} onChange={(event) => setFirstName(event.target.value)} />
        </Field>
        <Field label="Last name (optional)">
          <input className={fieldClassName} value={lastName} onChange={(event) => setLastName(event.target.value)} />
        </Field>
        <FormActions>
          <Button variant="outline" onClick={onClose}>
            Cancel
          </Button>
          <Button
            onClick={() => {
              const userId = `user-${Date.now()}`
              onCreate({
                userId,
                displayName: displayName.trim() || userId,
                firstName: firstName.trim() || undefined,
                lastName: lastName.trim() || undefined,
              })
              setDisplayName("")
              setFirstName("")
              setLastName("")
            }}
          >
            Create user
          </Button>
        </FormActions>
      </div>
    </Dialog>
  )
}
