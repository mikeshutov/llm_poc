import { formatProviderName } from "../../lib/model"

const PROVIDER_LOGOS: Record<string, string> = {
  openai: "openai",
  anthropic: "anthropic",
  google: "google",
  xai: "xai",
  mistral: "mistral",
  cohere: "cohere",
  deepseek: "deepseek",
}

const PROVIDER_COLORS: Record<string, string> = {
  openai: "bg-[#10a37f]",
  anthropic: "bg-[#d97757]",
  google: "bg-[#4285f4]",
  xai: "bg-black",
  mistral: "bg-[#ff7000]",
  cohere: "bg-[#39594d]",
  deepseek: "bg-[#4d6bfe]",
}

type ProviderCornerProps = {
  provider?: string
}

export function ProviderCorner({ provider }: ProviderCornerProps) {
  if (!provider) return null

  const normalized = provider.toLowerCase()
  const name = formatProviderName(provider)
  const icon = PROVIDER_LOGOS[normalized]

  return (
    <span
      aria-label={`${name} model provider`}
      className={`flex w-3.5 shrink-0 self-stretch items-center justify-center rounded-l-lg ${PROVIDER_COLORS[normalized] ?? "bg-marble-dim"}`}
      role="img"
      tabIndex={0}
      title={name}
    >
      {icon ? (
        <>
          <span className="text-[9px] font-bold leading-none text-white">{name.charAt(0).toUpperCase()}</span>
          <img alt="" className="absolute h-3 w-3" src={`https://cdn.simpleicons.org/${icon}/ffffff`} />
        </>
      ) : (
        <span className="text-[10px] font-bold text-white">{name.charAt(0).toUpperCase()}</span>
      )}
    </span>
  )
}
