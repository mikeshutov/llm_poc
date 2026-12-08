import { render, screen } from "../../test/test-utils"
import { describe, expect, it } from "vitest"
import { ThinkingBubble } from "./thinking-bubble"

describe("ThinkingBubble", () => {
  it("renders the assistant thinking bubble when visible", () => {
    render(<ThinkingBubble visible />)
    expect(screen.getByRole("status", { name: "Thinking" })).toBeInTheDocument()
    expect(screen.getByText("Assistant")).toBeInTheDocument()
    expect(screen.getByText("Thinking…")).toBeInTheDocument()
  })

  it("renders a live progress status when provided", () => {
    render(<ThinkingBubble visible status="Gathering information" />)
    expect(screen.getByText("Gathering information")).toBeInTheDocument()
  })

  it("does not render when hidden", () => {
    render(<ThinkingBubble visible={false} />)
    expect(screen.queryByRole("status")).not.toBeInTheDocument()
  })
})
