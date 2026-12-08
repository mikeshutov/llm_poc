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

  it("shows the current model next to send and opens model settings", async () => {
    const user = setupUser()
    const onOpenModelConfig = vi.fn()
    render(
      <ConversationComposer
        modelLabel="openai/gpt-5.6-luna"
        onOpenModelConfig={onOpenModelConfig}
        onSubmit={vi.fn()}
      />,
    )

    expect(screen.getByTitle("Model: openai/gpt-5.6-luna")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: /change conversation model/i }))
    expect(onOpenModelConfig).toHaveBeenCalledOnce()
  })

  it("defaults to polling and allows selecting the SSE transport", async () => {
    const user = setupUser()
    const onResponseModeChange = vi.fn()
    render(<ConversationComposer onSubmit={vi.fn()} onResponseModeChange={onResponseModeChange} />)

    const selector = screen.getByRole("combobox", { name: "Response mode" })
    expect(selector).toHaveValue("polling")
    await user.selectOptions(selector, "sse")
    expect(onResponseModeChange).toHaveBeenCalledWith("sse")
  })

  it("keeps the composer editable and changes to steering mode while processing", async () => {
    const user = setupUser()
    render(<ConversationComposer processing onSubmit={vi.fn()} />)

    const input = screen.getByRole("textbox", { name: /ask the assistant/i })
    expect(input).not.toBeDisabled()
    await user.type(input, "Use the weather data already found")
    expect(input).toHaveAttribute("placeholder", "Describe how you want to steer the current request…")
    expect(screen.getByRole("button", { name: /steer/i })).toBeEnabled()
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
