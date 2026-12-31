import { render, screen } from "../../test/test-utils"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { describe, expect, it, vi } from "vitest"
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

  it("retrieves and renders evidence referenced by a markdown directive", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify([
          {
            id: "c42_r8_e1",
            source: "magic",
            type: "magic_card_results",
            summary: "A card result",
            data: { title: "Fetched card" },
            metadata: {},
          },
        ]),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    )
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    render(
      <QueryClientProvider client={queryClient}>
        <AssistantResult content="Fallback" blocks={[{ id: "markdown", content: "Here is :cards[c42_r8_e1]" }]} />
      </QueryClientProvider>,
    )

    expect(await screen.findByText("Fetched card")).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/evidence?ids=c42_r8_e1",
      expect.objectContaining({ headers: expect.any(Object) }),
    )
    fetchMock.mockRestore()
  })
})
