import { Button } from "../../components/ui/button"
import { Card } from "../../components/card/card"
import { Dialog } from "../../components/ui/dialog"
import type { Job } from "../../types/domain"

export function JobsDialog({ open, jobs, onClose }: { open: boolean; jobs: Job[]; onClose: () => void }) {
  return (
    <Dialog open={open} title="Jobs" description="Manage recurring agent work." onClose={onClose}>
      <div className="mb-4 flex justify-end">
        <Button>New job</Button>
      </div>
      <div className="space-y-2">
        {jobs.map((job) => (
          <Card as="article" key={job.id} className="flex items-center justify-between p-3">
            <div>
              <div className="text-sm font-semibold text-[#f4f1e9]">{job.name}</div>
              <div className="text-xs text-[#aaa79e]">{job.schedule}</div>
            </div>
            <div className="flex items-center gap-2">
              <span className={job.enabled ? "text-xs text-emerald-300" : "text-xs text-[#aaa79e]"}>
                {job.enabled ? "Enabled" : "Disabled"}
              </span>
              <Button size="sm" variant="outline">
                Edit
              </Button>
            </div>
          </Card>
        ))}
      </div>
    </Dialog>
  )
}
