import { defineConfig } from "astro/config";

export default defineConfig({
  site: "https://deeplearning.cs.cmu.edu",
  base: "/shared",
  output: "static",
  build: {
    format: "file",
  },
});
