import { defineConfig } from 'vite';
import tailwind from '@tailwindcss/vite';
import solid from '@solidjs/vite-plugin';

export default defineConfig({
  plugins: [solid(), tailwind()],
  server: { port: 8501, strictPort: true, proxy: {
    '^/api/(?:rag/stream|embeddings/documents)(?:\\?|$)': { target: process.env.BACKEND_URL || 'http://127.0.0.1:8001', rewrite: path => path.slice(4) },
  } },
});
