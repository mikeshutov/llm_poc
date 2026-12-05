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
  return (
    <Dialog open={open} title="New user" description="Create a profile for a new user context." onClose={onClose}>
      <div className="space-y-4">
        <Field label="Display name">
          <input
            className={fieldClassName}
            placeholder="New user"
            value={displayName}
            onChange={(event) => setDisplayName(event.target.value)}
          />
        </Field>
        <Field label="First name">
          <input className={fieldClassName} />
        </Field>
        <Field label="Last name">
          <input className={fieldClassName} />
        </Field>
        <FormActions>
          <Button variant="outline" onClick={onClose}>
            Cancel
          </Button>
          <Button
            disabled={!displayName.trim()}
            onClick={() => {
              onCreate({ userId: `user-${Date.now()}`, displayName: displayName.trim() })
              setDisplayName("")
            }}
          >
            Create user
          </Button>
        </FormActions>
      </div>
    </Dialog>
  )
}
