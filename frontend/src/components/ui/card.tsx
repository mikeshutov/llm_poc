import type { HTMLAttributes } from "react"
import { classNames } from "../../lib/utils"

export const cardClassName = "rounded-lg border border-charcoal-border bg-charcoal"

type CardProps = HTMLAttributes<HTMLDivElement> & { as?: "div" | "article" }

export function Card({ as: Element = "div", className, ...props }: CardProps) {
  return <Element className={classNames(cardClassName, className)} {...props} />
}
