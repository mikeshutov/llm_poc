import { render, screen, setupUser } from "../../test/test-utils"
import { describe, expect, it, vi } from "vitest"
import { MessageList } from "./message-list"
import { testAssistantMessage } from "../../test/fixtures"

const messages = [
  {
    ...testAssistantMessage,
    content: "Here is an answer.",
    sources: [
      {
        sourceId: "source-1",
        title: "Reference",
        excerpt: "Supporting context.",
        imageUrl: "https://example.com/reference.jpg",
      },
    ],
  },
]

describe("MessageList", () => {
  it("opens sources and records feedback", async () => {
    const user = setupUser()
    const onFeedback = vi.fn()
    render(<MessageList messages={messages} onFeedback={onFeedback} onReplay={vi.fn()} />)
    await user.click(screen.getByRole("button", { name: /sources/i }))
    expect(screen.getByRole("dialog", { name: "Sources" })).toBeInTheDocument()
    expect(screen.getByRole("img")).toHaveAttribute("src", "https://example.com/reference.jpg")
    await user.click(screen.getByRole("button", { name: "Close dialog" }))
    await user.click(screen.getByRole("button", { name: "Thumbs up" }))
    await user.click(screen.getByRole("button", { name: /save feedback/i }))
    expect(onFeedback).toHaveBeenCalledWith("assistant-1", "up")
  })
})
