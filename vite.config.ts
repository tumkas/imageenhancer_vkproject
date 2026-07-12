import { defineConfig } from 'vite';

export default defineConfig({
  build: {
    target: 'esnext',
    chunkSizeWarningLimit: 9000
  },
  worker: {
    format: 'es'
  }
});