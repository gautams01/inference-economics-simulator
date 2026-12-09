import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "node:path";
// Four pages: v1 (index.html, tabbed), v2 (v2.html, one page, hourly simulation), v3 (v3.html, v2 plus
// reserved-commitment planning; frozen) and v4 (v4.html, the working copy for new features).
export default defineConfig({
  plugins: [react()],
  build: { rollupOptions: { input: { main: resolve(__dirname, "index.html"), v2: resolve(__dirname, "v2.html"), v3: resolve(__dirname, "v3.html"), v4: resolve(__dirname, "v4.html") } } },
});
