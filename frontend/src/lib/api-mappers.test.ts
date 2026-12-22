import { describe, expect, it } from "vitest"
import { toMessage } from "./api-mappers"

describe("toMessage", () => {
  it("preserves steering metadata when loading a message", () => {
    const message = toMessage({
      message_id: "message-1",
      roundtrip_id: "roundtrip-1",
      conversation_id: "conversation-1",
      role: "user",
      content: "Continue with the second option",
      created_at: "2026-01-01T00:00:00Z",
      metadata: { steering: true },
      payload: {},
    })

    expect(message.metadata?.steering).toBe(true)
  })
})
