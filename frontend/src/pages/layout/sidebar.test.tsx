import { render, screen, setupUser } from "../../test/test-utils"
import { describe, expect, it, vi } from "vitest"
import { Sidebar } from "./sidebar"
import { testConversation } from "../../test/fixtures"

const conversations = [{ ...testConversation, id: "conversation-1", title: "Explore a new topic", updatedAt: "Today" }]
const props = {
  conversations,
  activeConversation: "conversation-1",
  open: false,
  onClose: vi.fn(),
  onNewSearch: vi.fn(),
  onSelectConversation: vi.fn(),
  onDeleteConversation: vi.fn(),
  onOpenModelConfig: vi.fn(),
}

describe("Sidebar", () => {
  it("renders conversations and conversation actions", () => {
    render(<Sidebar {...props} />)
    expect(screen.getByText("LLM POC")).toBeInTheDocument()
    expect(screen.getByText("Explore a new topic")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /new conversation/i })).toBeInTheDocument()
  })

  it("notifies when a conversation is selected", async () => {
    const user = setupUser()
    render(<Sidebar {...props} />)
    await user.click(screen.getByRole("button", { name: "Explore a new topic Today" }))
    expect(props.onSelectConversation).toHaveBeenCalledWith("conversation-1")
  })
})
