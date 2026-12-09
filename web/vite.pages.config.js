import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "node:path";
// GitHub Pages build: the current dashboard (v4) only, with relative paths so it works under /<repo>/.
// `npm run build:pages` writes dist-pages/, with v4.html copied to index.html.
export default defineConfig({
  plugins: [react()],
  base: "./",
  build: { outDir: "dist-pages", emptyOutDir: true, rollupOptions: { input: { v4: resolve(__dirname, "v4.html") } } },
});
