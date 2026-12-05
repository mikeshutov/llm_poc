import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"
import { Header } from "./header"

describe("Header", () => {
  it("opens the sidebar from the mobile menu button", async () => {
    const user = userEvent.setup()
    const onOpenSidebar = vi.fn()
    render(<Header onOpenSidebar={onOpenSidebar} />)

    await user.click(screen.getByRole("button", { name: /open sidebar/i }))

    expect(onOpenSidebar).toHaveBeenCalledOnce()
  })
})
