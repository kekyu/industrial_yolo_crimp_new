import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// dev: npm run dev → http://localhost:5173, /api 代理到后端 8765
// build: npm run build → dist/, 由 FastAPI 托管(演示模式)
export default defineConfig({
  plugins: [vue()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8765'
    }
  }
})
