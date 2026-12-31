import { describe, expect, it } from "vitest"
import { parseMarkdownComponents } from "./markdown-evidence-components"

describe("markdown evidence components", () => {
  it("parses a single scoped evidence ID", () => {
    expect(parseMarkdownComponents("Before :cards[c42_r8_e1] after")).toEqual([
      { kind: "text", value: "Before " },
      { kind: "component", name: "cards", evidenceIds: ["c42_r8_e1"], source: ":cards[c42_r8_e1]" },
      { kind: "text", value: " after" },
    ])
  })

  it("parses and de-duplicates multiple scoped IDs", () => {
    expect(parseMarkdownComponents(":cards[c42_r8_e1, c42_r8_e2, c42_r8_e1]")).toEqual([
      {
        kind: "component",
        name: "cards",
        evidenceIds: ["c42_r8_e1", "c42_r8_e2"],
        source: ":cards[c42_r8_e1, c42_r8_e2, c42_r8_e1]",
      },
    ])
  })

  it("leaves unknown and malformed directives readable", () => {
    expect(parseMarkdownComponents("Use :unknown[c42_r8_e1] and :cards[]")).toEqual([
      { kind: "text", value: "Use :unknown[c42_r8_e1] and :cards[]" },
    ])
  })
})
