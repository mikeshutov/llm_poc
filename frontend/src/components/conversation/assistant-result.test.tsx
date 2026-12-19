import { render, screen } from "../../test/test-utils"
import { describe, expect, it } from "vitest"
import { AssistantResult } from "./assistant-result"

describe("AssistantResult", () => {
  it("renders markdown without the temporary structured card grid", () => {
    render(
      <AssistantResult
        content="Fallback"
        blocks={[
          { id: "markdown", kind: "markdown", content: "**Answer**" },
          {
            id: "cards",
            kind: "cards",
            cards: [{ id: "card-1", title: "Reference", description: "A useful source.", source: "Example" }],
          },
        ]}
      />,
    )
    expect(screen.getByText("Answer")).toBeInTheDocument()
    expect(screen.queryByText("Reference")).not.toBeInTheDocument()
    expect(screen.queryByText("A useful source.")).not.toBeInTheDocument()
  })

  it("renders common markdown structures", () => {
    render(
      <AssistantResult
        content="Fallback"
        blocks={[
          {
            id: "markdown",
            kind: "markdown",
            content: "# Heading\n\n- First item\n- Second item\n\n`inline code`\n\n```ts\nconst answer = true\n```",
          },
        ]}
      />,
    )

    expect(screen.getByRole("heading", { name: "Heading" })).toBeInTheDocument()
    expect(screen.getByRole("list")).toBeInTheDocument()
    expect(screen.getByText("First item")).toBeInTheDocument()
    expect(screen.getByText("inline code")).toBeInTheDocument()
    expect(screen.getByText("const answer = true")).toBeInTheDocument()
  })

  it("renders markdown links with their URL instead of leaking renderer props", () => {
    render(
      <AssistantResult
        content="Fallback"
        blocks={[{ id: "markdown", kind: "markdown", content: "[Download report](sandbox:/api/files/report.md)" }]}
      />,
    )

    const link = screen.getByRole("link", { name: "Download report" })
    expect(link).toHaveAttribute("href", "/api/files/report.md")
    expect(link).not.toHaveAttribute("node")
  })

  it("renders evidence links, meal cards, and rulings", () => {
    render(
      <AssistantResult
        content="Results"
        blocks={[
          {
            id: "evidence",
            content: "Useful findings",
            evidence: [
              {
                id: "meal-1",
                source: "meal_search",
                type: "meal_results",
                summary: "A quick dinner",
                data: {
                  title: "Pasta",
                  image_url: "https://example.com/pasta.jpg",
                  urls: [{ url: "https://example.com/pasta" }],
                },
                metadata: { category: "Dinner", area: "Italian" },
              },
              {
                id: "rule-1",
                source: "magic",
                type: "rules",
                summary: "This card enters tapped.",
                data: { published_at: "2026-01-01" },
                metadata: {},
              },
            ],
          },
        ]}
      />,
    )

    expect(screen.getAllByText("Pasta")).not.toHaveLength(0)
    expect(screen.getByText("Dinner | Italian")).toBeInTheDocument()
    expect(screen.getByText("This card enters tapped.")).toBeInTheDocument()
  })
})
