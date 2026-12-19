import fs from "node:fs";

/**
 * Assembles the final static GitHub Pages output in `_site/`.
 *
 * Why this script exists:
 * - `S27/` and `shared/` are built separately by Astro into their own `dist/` folders.
 * - GitHub Pages serves one root directory (`_site/`), so we combine both builds
 *   alongside the static legacy semester folders (`F20`–`S26`), `CNAME`, and root `index.html`.
 * - Before binary assets are moved into each package's `public/` directory, we also
 *   copy any existing asset folders/files so local and CI builds never break.
 */

const LEGACY_SEMESTERS = [
  "F20",
  "F21",
  "F22",
  "F23",
  "F24",
  "F25",
  "F26",
  "S20",
  "S21",
  "S22",
  "S23",
  "S24",
  "S25",
  "S26",
];

const S27_LEGACY_ASSETS = ["images", "documents"];

const SHARED_LEGACY_ASSETS = [
  "images",
  "projects",
  "readings",
  "favicon.ico",
  "main.3.css",
  "project.css",
  "TAs.css",
  "tas-hall-of-fame.css",
  "tas-hall-of-fame.js",
  "load_squares.js",
  "load_suggestions.js",
];

function copyIfExists(src, dest) {
  if (fs.existsSync(src)) {
    fs.cpSync(src, dest, { recursive: true });
  }
}

// Start from a clean output directory.
fs.rmSync("_site", { recursive: true, force: true });
fs.mkdirSync("_site/S27", { recursive: true });
fs.mkdirSync("_site/shared", { recursive: true });

// 1. Copy the built Astro sites.
fs.cpSync("S27/dist", "_site/S27", { recursive: true });
fs.cpSync("shared/dist", "_site/shared", { recursive: true });

// 2. Copy static assets that may still live outside `public/` during migration.
for (const asset of S27_LEGACY_ASSETS) {
  copyIfExists(`S27/${asset}`, `_site/S27/${asset}`);
}
for (const asset of SHARED_LEGACY_ASSETS) {
  copyIfExists(`shared/${asset}`, `_site/shared/${asset}`);
}

// 3. Copy archived semesters so cross-semester links stay live.
for (const semester of LEGACY_SEMESTERS) {
  copyIfExists(semester, `_site/${semester}`);
}

// 4. Copy root GitHub Pages files (custom domain + redirect page).
fs.copyFileSync("CNAME", "_site/CNAME");
fs.copyFileSync("index.html", "_site/index.html");
