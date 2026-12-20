import js from "@eslint/js"
import globals from "globals"
import ts from "typescript-eslint"
import hooks from "eslint-plugin-react-hooks"
export default [
 js.configs.recommended,
 ...ts.configs.recommended,
 { files:["src/**/*.{ts,tsx}"],languageOptions:{globals:globals.browser},plugins:{"react-hooks":hooks},
   rules:{"react-hooks/rules-of-hooks":"error","react-hooks/exhaustive-deps":"warn","@typescript-eslint/no-explicit-any":"error"} }
]
