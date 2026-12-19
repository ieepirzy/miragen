import { fileURLToPath, URL } from 'node:url'
import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// The console process (miragen-console) serves the built UI from miragen/console/static.
// In development, Vite proxies /api to it: run `miragen-console --demo --dev-origin
// http://localhost:5173` beside `npm run dev`.
export default defineConfig({
  plugins: [vue()],
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
  build: {
    outDir: '../miragen/console/static',
    emptyOutDir: true,
    // Keep backdrop-filter unprefixed: lowering it for old Safari drops the blur in Chromium.
    cssTarget: ['chrome120', 'safari17', 'firefox120'],
  },
  server: {
    proxy: { '/api': { target: 'http://127.0.0.1:8430', changeOrigin: true } },
  },
})
