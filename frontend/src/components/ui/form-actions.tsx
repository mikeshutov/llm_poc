import type { HTMLAttributes } from "react"
import { classNames } from "../../lib/utils"

export function FormActions({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return <div className={classNames("flex justify-end gap-2", className)} {...props} />
}
