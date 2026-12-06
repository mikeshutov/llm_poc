/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react"

export default {
  plugins: [react()],
  test: {
    globals: true,
    environment: "jsdom",
    setupFiles: "./src/test/setup.ts",
    css: true,
  },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://localhost:8090",
    },
  },
}
