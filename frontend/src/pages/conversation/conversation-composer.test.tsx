import { render, screen, setupUser } from "../../test/test-utils"
import { fireEvent } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { ConversationComposer } from "./conversation-composer"

describe("ConversationComposer", () => {
  it("submits text and supports attaching a file", async () => {
    const user = setupUser()
    const onSubmit = vi.fn()
    render(<ConversationComposer onSubmit={onSubmit} />)
    await user.type(screen.getByRole("textbox", { name: /ask the assistant/i }), "Explain this")
    await user.click(screen.getByRole("button", { name: /send/i }))
    expect(onSubmit).toHaveBeenCalledWith("Explain this", undefined)
  })

  it("disables sending while a turn is pending", () => {
    render(<ConversationComposer disabled onSubmit={vi.fn()} />)
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled()
  })

  it("accepts a dropped file", async () => {
    const user = setupUser()
    const onSubmit = vi.fn()
    const file = new File(["file contents"], "notes.txt", { type: "text/plain" })
    render(<ConversationComposer onSubmit={onSubmit} />)

    fireEvent.drop(screen.getByTestId("file-drop-zone"), { dataTransfer: { files: [file] } })
    expect(screen.getByText("notes.txt")).toBeInTheDocument()
    await user.type(screen.getByRole("textbox", { name: /ask the assistant/i }), "Review this")
    await user.click(screen.getByRole("button", { name: /send/i }))

    expect(onSubmit).toHaveBeenCalledWith("Review this", file)
  })
})
