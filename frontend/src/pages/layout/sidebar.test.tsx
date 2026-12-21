import { render, screen, setupUser } from "../../test/test-utils"
import { describe, expect, it, vi } from "vitest"
import { Sidebar } from "./sidebar"
import { formatDateTime } from "../../lib/date"
import { testConversation } from "../../test/fixtures"

const conversations = [
  {
    ...testConversation,
    id: "conversation-1",
    title: "Explore a new topic",
    createdAt: "2026-01-01T12:00:00.000Z",
    updatedAt: "2026-01-02T12:00:00.000Z",
  },
]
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
    await user.click(
      screen.getByRole("button", {
        name: `Explore a new topic ${formatDateTime("2026-01-01T12:00:00.000Z")}`,
      }),
    )
    expect(props.onSelectConversation).toHaveBeenCalledWith("conversation-1")
  })

  it("shows active conversation statuses", () => {
    render(
      <Sidebar
        {...props}
        conversations={[
          { ...conversations[0], status: "running" },
          { ...conversations[0], id: "conversation-2", title: "Needs an answer", status: "waiting_for_input" },
        ]}
      />,
    )

    expect(screen.getByLabelText("Running")).toBeInTheDocument()
    expect(screen.getByLabelText("Question pending")).toBeInTheDocument()
  })
})
