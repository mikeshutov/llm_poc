import { describe, expect, it } from "vitest"
import { resolveApiResourceUrl } from "./client"

describe("resolveApiResourceUrl", () => {
  it("routes managed API files to the API origin", () => {
    expect(resolveApiResourceUrl("/api/files/user-123/report.pdf")).toBe("/api/files/user-123/report.pdf")
  })

  it("routes legacy managed-file paths to the API origin", () => {
    expect(resolveApiResourceUrl("/app/static/files/user-123/report.pdf")).toBe("/api/files/user-123/report.pdf")
  })

  it("preserves external URLs", () => {
    expect(resolveApiResourceUrl("https://example.com/report.pdf")).toBe("https://example.com/report.pdf")
  })

  it("maps sandbox API URLs to the application API", () => {
    expect(resolveApiResourceUrl("sandbox:/api/files/anonymous/report.pdf")).toBe("/api/files/anonymous/report.pdf")
  })
})
