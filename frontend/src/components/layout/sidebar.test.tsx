import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"
import { Sidebar } from "./sidebar"

const conversations = [{ title: "Explore a new topic", date: "Today" }]

describe("Sidebar", () => {
  it("renders recent searches and navigation actions", () => {
    render(<Sidebar conversations={conversations} activeConversation={0} open={false} onClose={vi.fn()} onNewSearch={vi.fn()} onSelectConversation={vi.fn()} />)

    expect(screen.getByText("LLM POC")).toBeInTheDocument()
    expect(screen.getByText("Explore a new topic")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /new search/i })).toBeInTheDocument()
  })

  it("notifies when a search or conversation is selected", async () => {
    const user = userEvent.setup()
    const onNewSearch = vi.fn()
    const onSelectConversation = vi.fn()
    render(<Sidebar conversations={conversations} activeConversation={0} open={false} onClose={vi.fn()} onNewSearch={onNewSearch} onSelectConversation={onSelectConversation} />)

    await user.click(screen.getByRole("button", { name: /new search/i }))
    await user.click(screen.getByRole("button", { name: /explore a new topic/i }))

    expect(onNewSearch).toHaveBeenCalledOnce()
    expect(onSelectConversation).toHaveBeenCalledWith(0)
  })
})
