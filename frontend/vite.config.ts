import {defineConfig} from "vitest/config"
import react from "@vitejs/plugin-react"

export default defineConfig({
 plugins:[react()],
 build:{outDir:"../src/blindspot/ui",emptyOutDir:true,assetsInlineLimit:0},
 test:{environment:"jsdom", setupFiles:["./src/testSetup.ts"],clearMocks:true}
})
