import { render, screen, setupUser } from "../../test/test-utils"
import { describe, expect, it, vi } from "vitest"
import { Header } from "./header"

const conversation = {
  id: "conversation-1",
  title: "New conversation",
  updatedAt: "2026-01-01T00:00:00Z",
  messages: [],
}

describe("Header", () => {
  it("opens the sidebar from the mobile menu button", async () => {
    const user = setupUser()
    const onOpenSidebar = vi.fn()
    render(
      <Header
        conversation={conversation}
        users={[{ userId: "anonymous", displayName: "Anonymous" }]}
        selectedUserId="anonymous"
        onOpenSidebar={onOpenSidebar}
        onSelectUser={vi.fn()}
        onNewUser={vi.fn()}
        onOpenProfile={vi.fn()}
        onOpenAgents={vi.fn()}
        onOpenJobs={vi.fn()}
      />,
    )

    await user.click(screen.getByRole("button", { name: /open sidebar/i }))

    expect(onOpenSidebar).toHaveBeenCalledOnce()
  })

  it("keeps user actions in the top-right user menu", async () => {
    const user = setupUser()
    const onOpenProfile = vi.fn()
    const onOpenAgents = vi.fn()
    const onOpenJobs = vi.fn()
    render(
      <Header
        conversation={conversation}
        users={[{ userId: "anonymous", displayName: "Anonymous" }]}
        selectedUserId="anonymous"
        onOpenSidebar={vi.fn()}
        onSelectUser={vi.fn()}
        onNewUser={vi.fn()}
        onOpenProfile={onOpenProfile}
        onOpenAgents={onOpenAgents}
        onOpenJobs={onOpenJobs}
      />,
    )

    await user.click(screen.getByRole("button", { name: /open user menu/i }))
    expect(screen.getByRole("menu")).toBeInTheDocument()

    await user.click(screen.getByRole("menuitem", { name: /profile details/i }))
    expect(onOpenProfile).toHaveBeenCalledOnce()
  })

  it("selects a user from the dropdown and keeps new user separate", async () => {
    const user = setupUser()
    const onSelectUser = vi.fn()
    const onNewUser = vi.fn()
    render(
      <Header
        conversation={conversation}
        users={[
          { userId: "anonymous", displayName: "Anonymous" },
          { userId: "mike", displayName: "Mike" },
        ]}
        selectedUserId="anonymous"
        onOpenSidebar={vi.fn()}
        onSelectUser={onSelectUser}
        onNewUser={onNewUser}
        onOpenProfile={vi.fn()}
        onOpenAgents={vi.fn()}
        onOpenJobs={vi.fn()}
      />,
    )

    await user.click(screen.getByRole("button", { name: /open user menu/i }))
    await user.click(screen.getByRole("menuitem", { name: /new user/i }))
    expect(onNewUser).toHaveBeenCalledOnce()

    await user.click(screen.getByRole("button", { name: /open user menu/i }))
    await user.selectOptions(screen.getByRole("combobox", { name: /select user/i }), "mike")
    expect(onSelectUser).toHaveBeenCalledWith("mike")
  })
})
