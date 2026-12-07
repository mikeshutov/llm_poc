import { describe, expect, it } from "vitest"
import { appQueryKeys } from "./app-queries"
import { toConversation } from "../lib/api-mappers"

describe("application query keys", () => {
  it("isolates conversation data by user and conversation", () => {
    expect(appQueryKeys.conversations("user-a")).not.toEqual(appQueryKeys.conversations("user-b"))
    expect(appQueryKeys.conversationMessages("user-a", "conversation-a")).not.toEqual(
      appQueryKeys.conversationMessages("user-a", "conversation-b"),
    )
  })
})

describe("conversation mapping", () => {
  it("applies the frontend default when the API title is empty", () => {
    expect(
      toConversation({
        conversation_id: "conversation-a",
        user_id: "user-a",
        title: null,
        metadata: {},
      }).title,
    ).toBe("New conversation")
  })
})
