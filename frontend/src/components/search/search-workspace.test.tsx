import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it } from "vitest"
import { SearchWorkspace } from "./search-workspace"

describe("SearchWorkspace", () => {
  it("renders the search prompt and example queries", () => {
    render(<SearchWorkspace />)

    expect(screen.getByText("Agent workspace")).toBeInTheDocument()
    expect(screen.getByRole("heading", { name: /what are you looking for/i })).toBeInTheDocument()
    expect(screen.getByRole("textbox", { name: /ask the assistant/i })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "summarize this document" })).toBeInTheDocument()
  })

  it("lets users choose an example query", async () => {
    const user = userEvent.setup()
    render(<SearchWorkspace />)
    const input = screen.getByRole("textbox", { name: /ask the assistant/i })

    await user.click(screen.getByRole("button", { name: "summarize this document" }))

    expect(input).toHaveValue("summarize this document")
  })
})
