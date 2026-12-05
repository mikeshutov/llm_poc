import type { Config } from "tailwindcss"
import { colors } from "./src/styles/colors"

export default {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        charcoal: colors.charcoal,
        "charcoal-surface": colors.charcoalSurface,
        "charcoal-raised": colors.charcoalRaised,
        "charcoal-hover": colors.charcoalHover,
        "charcoal-border": colors.charcoalBorder,
        "charcoal-subtle-border": colors.charcoalSubtleBorder,
        marble: colors.marble,
        "marble-bright": colors.marbleBright,
        "marble-muted": colors.marbleMuted,
        "marble-dim": colors.marbleDim,
        "marble-faint": colors.marbleFaint,
        "marble-border": colors.marbleBorder,
        "marble-shadow": colors.marbleShadow,
        "marble-surface": colors.marbleSurface,
        "marble-raised": colors.marbleRaised,
        "marble-text": colors.marbleText,
        "marble-placeholder": colors.marblePlaceholder,
        "warm-accent": colors.warmAccent,
        "warm-accent-dark": colors.warmAccentDark,
        "marble-border-light": colors.marbleBorderLight,
        avatar: colors.avatar,
        border: "hsl(var(--border))",
        input: "hsl(var(--input))",
        ring: "hsl(var(--ring))",
        background: "hsl(var(--background))",
        foreground: "hsl(var(--foreground))",
        muted: { DEFAULT: "hsl(var(--muted))", foreground: "hsl(var(--muted-foreground))" },
        primary: { DEFAULT: "hsl(var(--primary))", foreground: "hsl(var(--primary-foreground))" },
        accent: { DEFAULT: "hsl(var(--accent))", foreground: "hsl(var(--accent-foreground))" },
      },
      borderRadius: { lg: "var(--radius)", md: "calc(var(--radius) - 2px)", sm: "calc(var(--radius) - 4px)" },
    },
  },
  plugins: [],
} satisfies Config
