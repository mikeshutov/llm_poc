import { describe, expect, it } from "vitest"
import { toMessage, toRoundtripMessages } from "./api-mappers"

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

  it("maps persisted attachment metadata back onto the message", () => {
    const message = toMessage({
      message_id: "message-2",
      roundtrip_id: "roundtrip-1",
      conversation_id: "conversation-1",
      role: "user",
      content: "Review this image",
      created_at: "2026-01-01T00:00:00Z",
      metadata: {
        attachments: [{ asset_id: "asset-1", filename: "photo.png", content_type: "image/png" }],
      },
      payload: {},
    })

    expect(message.attachments).toEqual([{ assetId: "asset-1", name: "photo.png", type: "image/png", status: "ready" }])
  })
})

describe("toRoundtripMessages", () => {
  it("preserves the ordered messages in a roundtrip", () => {
    const messages = toRoundtripMessages({
      roundtrip_id: "roundtrip-1",
      conversation_id: "conversation-1",
      status: "pending",
      messages: [
        {
          message_id: "message-1",
          roundtrip_id: "roundtrip-1",
          conversation_id: "conversation-1",
          role: "user",
          content: "Original request",
          created_at: "2026-01-01T00:00:00Z",
          metadata: {},
          payload: {},
        },
        {
          message_id: "message-2",
          roundtrip_id: "roundtrip-1",
          conversation_id: "conversation-1",
          role: "user",
          content: "Steering request",
          created_at: "2026-01-01T00:00:01Z",
          metadata: { steering: true },
          payload: {},
        },
      ],
    })

    expect(messages.map((message) => message.content)).toEqual(["Original request", "Steering request"])
  })
})
