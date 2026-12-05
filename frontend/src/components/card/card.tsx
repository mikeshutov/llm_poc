import type { HTMLAttributes } from "react"
import { classNames } from "../../lib/utils"

export const cardClassName = "rounded-lg border border-[#4a4741] bg-[#292927]"

type CardProps = HTMLAttributes<HTMLDivElement> & { as?: "div" | "article" }

export function Card({ as: Element = "div", className, ...props }: CardProps) {
  return <Element className={classNames(cardClassName, className)} {...props} />
}
