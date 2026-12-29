import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// 서버(FastAPI)는 127.0.0.1:8000에서 따로 켠다. 개발 중에는 /api 요청을 그쪽으로 넘겨서
// 브라우저 입장에서는 같은 주소라 CORS 설정 없이 쓸 수 있다
const API_SERVER = 'http://127.0.0.1:8000'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': API_SERVER,
      '/health': API_SERVER,
    },
  },
})
