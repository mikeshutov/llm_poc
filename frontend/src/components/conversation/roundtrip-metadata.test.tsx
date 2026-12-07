import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { RoundtripMetadata } from "./roundtrip-metadata"

describe("RoundtripMetadata", () => {
  it("renders compact model and total usage with input/output details on hover", () => {
    render(
      <RoundtripMetadata
        metadata={{
          model: "test-model",
          inputTokens: 120,
          outputTokens: 30,
          totalTokens: 150,
          totalLatencyMs: 1250,
          estimatedCost: "0.0042",
        }}
      />,
    )

    expect(screen.getByText(/test-model.*150 tokens/)).toBeInTheDocument()
    expect(screen.getByText(/1\.3s.*\$0\.0042/)).toBeInTheDocument()
    expect(screen.getByRole("tooltip")).toHaveTextContent(/120 in.*30 out/)
  })
})
