import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import { fileURLToPath } from 'node:url'

const proxy = { '/api': 'http://127.0.0.1:8000' }
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), ['VITE_', 'REACT_APP_API_URL'])
  // Honor the original Netlify environment variable as well as the new Vite name.
  const base = env.VITE_API_URL || env.REACT_APP_API_URL || '/api'
  return {
    plugins: [react()],
    define: { __API_URL__: JSON.stringify(base.replace(/\/+$/, '')) },
    build: { outDir: 'build' },
    server: {
      port: 3000, proxy,
      fs: { allow: ['.', fileURLToPath(new URL('../data/laws.json', import.meta.url))] }
    },
    preview: { proxy },
  }
})
