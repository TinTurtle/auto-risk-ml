/// <reference types="vite/client" />

declare global {
  interface ImportMetaEnv {
    readonly VITE_API_BASE_URL?: string
    readonly VITE_ENABLE_ADMIN?: 'true' | 'false'
  }

  interface ImportMeta {
    readonly env: ImportMetaEnv
  }
}

export {}
