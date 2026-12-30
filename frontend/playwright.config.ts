import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  use: { baseURL: 'http://127.0.0.1:8512', launchOptions: { executablePath: process.env.CHROMIUM_PATH } },
  webServer: { command: 'npm run dev -- --host 127.0.0.1 --port 8512 --bypass-lock', url: 'http://127.0.0.1:8512' },
});
