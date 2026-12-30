import { defineConfig } from 'vite';
import solid from '@solidjs/vite-plugin';

export default defineConfig({
  plugins: [solid()],
  server: { port: 8501, strictPort: true, proxy: {
    // Nur was die Oberfläche braucht. Muss zu nginx.conf passen.
    '^/api/(?:rag/stream|embeddings/documents|collection/(?:[^/?]+/documents(?:/content)?)?)(?:\\?|$)': {
      target: process.env.BACKEND_URL || 'http://127.0.0.1:8001', rewrite: path => path.slice(4),
    },
  } },
});
