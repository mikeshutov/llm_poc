import { render, screen } from "../../test/test-utils"
import { describe, expect, it } from "vitest"
import { AssistantResult } from "./assistant-result"

describe("AssistantResult", () => {
  it("renders markdown and structured evidence cards", () => {
    render(
      <AssistantResult
        content="Fallback"
        blocks={[
          { id: "markdown", kind: "markdown", content: "**Answer**" },
          {
            id: "cards",
            kind: "cards",
            cards: [{ id: "card-1", title: "Reference", description: "A useful source.", source: "Example" }],
          },
        ]}
      />,
    )
    expect(screen.getByText("Answer")).toBeInTheDocument()
    expect(screen.getByText("Reference")).toBeInTheDocument()
    expect(screen.getByText("A useful source.")).toBeInTheDocument()
  })
})
