import { defineConfig } from 'vite';

export default defineConfig({
  base: '/imageenhancer_vkproject/',
  build: {
    target: 'esnext',
    chunkSizeWarningLimit: 9000
  },
  worker: {
    format: 'es'
  }
});