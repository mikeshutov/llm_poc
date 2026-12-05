export { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"

export { userEvent }
export const setupUser = () => userEvent.setup()
