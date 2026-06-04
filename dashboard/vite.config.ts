import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: {
    chunkSizeWarningLimit: 550,
    rollupOptions: {
      output: {
        manualChunks: {
          "chart-vendor": ["recharts"],
          "map-vendor": ["leaflet", "leaflet.heat", "react-leaflet"],
          "motion-vendor": ["framer-motion"],
        },
      },
    },
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
        // Greedy optimization can take a couple minutes for large K (e.g., 90).
        // Increase proxy timeouts so the dev dashboard doesn't fail with a 500/timeout.
        timeout: 10 * 60 * 1000,
        proxyTimeout: 10 * 60 * 1000,
      },
    },
  },
});
