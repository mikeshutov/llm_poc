import { useState } from "react"
import { Button } from "../../components/ui/button"
import { Card } from "../../components/card/card"
import { Dialog } from "../../components/ui/dialog"
import { Field, fieldClassName } from "../../components/ui/field"
import { FormActions } from "../../components/ui/form-actions"
import type { Agent } from "../../types/domain"

export function AgentsDialog({ open, agents, onClose }: { open: boolean; agents: Agent[]; onClose: () => void }) {
  const [creating, setCreating] = useState(false)
  return (
    <Dialog open={open} title="User agents" description="Configure specialized agents for this user." onClose={onClose}>
      {creating ? (
        <AgentForm onCancel={() => setCreating(false)} />
      ) : (
        <>
          <div className="mb-4 flex justify-end">
            <Button onClick={() => setCreating(true)}>New agent</Button>
          </div>
          <div className="space-y-2">
            {agents.map((agent) => (
              <Card as="article" key={agent.id} className="flex items-center justify-between p-3">
                <div>
                  <div className="text-sm font-semibold text-[#f4f1e9]">{agent.name}</div>
                  <div className="text-xs text-[#aaa79e]">{agent.description}</div>
                </div>
                <div className="flex gap-2">
                  <Button size="sm" variant="outline">
                    Edit
                  </Button>
                  <Button size="sm" variant="ghost">
                    Delete
                  </Button>
                </div>
              </Card>
            ))}
          </div>
        </>
      )}
    </Dialog>
  )
}

function AgentForm({ onCancel }: { onCancel: () => void }) {
  return (
    <div className="space-y-4">
      <Field label="Name">
        <input className={fieldClassName} placeholder="Research assistant" />
      </Field>
      <Field label="Description">
        <textarea className={fieldClassName} rows={3} />
      </Field>
      <Field label="Max turns">
        <input className={fieldClassName} type="number" defaultValue={8} />
      </Field>
      <FormActions>
        <Button variant="outline" onClick={onCancel}>
          Cancel
        </Button>
        <Button onClick={onCancel}>Save agent</Button>
      </FormActions>
    </div>
  )
}
