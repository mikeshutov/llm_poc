import { Field, selectClassName } from "../ui/field"
import { formatProviderName } from "../../lib/model"

export const MODEL_OPTIONS: Record<string, string[]> = {
  openai: [
    "gpt-6-luna",
    "gpt-6.1-sol",
    "gpt-6-astra",
    "gpt-5.6-cyber",
    "gpt-5.6-luna",
    "gpt-5.6-terra",
    "gpt-5.6-sol",
    "o3",
    "o4-mini",
  ],
  anthropic: ["claude-haiku-4-5", "claude-sonnet-4-6", "claude-opus-4-6", "claude-sonnet-5", "claude-opus-4-8"],
  google: ["gemini-4-argon", "gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"],
  xai: ["grok-4.6", "grok-4.3", "grok-4.20", "grok-4.5"],
  mistral: ["mistral-large-4", "mistral-small-4", "codestral", "mistral-small-latest", "mistral-large-latest"],
  cohere: ["command-a-03-2025", "command-a-plus-05-2026"],
  deepseek: ["deepseek-flash", "deepseek-v4-pro", "deepseek-v4-flash"],
}

export function ModelPicker({
  provider,
  model,
  onProviderChange,
  onModelChange,
}: {
  provider: string
  model: string
  onProviderChange: (provider: string) => void
  onModelChange: (model: string) => void
}) {
  const models = MODEL_OPTIONS[provider] ?? []
  return (
    <div className="space-y-4">
      <Field label="Provider">
        <select className={selectClassName} value={provider} onChange={(event) => onProviderChange(event.target.value)}>
          {Object.keys(MODEL_OPTIONS).map((value) => (
            <option key={value} value={value}>
              {formatProviderName(value)}
            </option>
          ))}
        </select>
      </Field>
      <Field label="Model">
        <select className={selectClassName} value={model} onChange={(event) => onModelChange(event.target.value)}>
          {models.map((value) => (
            <option key={value} value={value}>
              {value}
            </option>
          ))}
        </select>
      </Field>
    </div>
  )
}
