import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "astro/config";

export default defineConfig({
  site: "https://deeplearning.cs.cmu.edu",
  base: "/S27",
  output: "static",
  vite: {
    plugins: [tailwindcss()],
  },
});
