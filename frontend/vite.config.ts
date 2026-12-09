import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

const proxy = { '/v1': process.env.B24_BACKEND_URL ?? 'http://127.0.0.1:8000' };

export default defineConfig({
  plugins: [react()],
  server: { host: '127.0.0.1', proxy },
  preview: { host: '127.0.0.1', proxy },
  build: { rollupOptions: { output: { manualChunks: { react: ['react', 'react-dom', 'react-router-dom'], charts: ['recharts'] } } } },
  test: { environment: 'jsdom', include: ['src/**/*.test.{ts,tsx}'] },
});
