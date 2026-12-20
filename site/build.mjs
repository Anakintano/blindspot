import { cp, mkdir, readdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const site = dirname(fileURLToPath(import.meta.url));
const repo = dirname(site);
const destination = join(site, "dist");
const media = join(destination, "media");
const dashboard = join(repo, "src", "blindspot", "ui");

await mkdir(media, { recursive: true });
await cp(join(site, "public"), destination, { recursive: true });

const fonts = await readdir(join(dashboard, "assets"));
const font = fonts.find((file) => /^public-sans-latin-wght-normal-.+\.woff2$/.test(file));
if (!font) throw new Error("The bundled Public Sans font is missing.");

await Promise.all([
  cp(join(dashboard, "assets", font), join(media, "public-sans.woff2")),
  cp(join(dashboard, "licenses", "public-sans.txt"), join(media, "public-sans-license.txt")),
  cp(join(dashboard, "mark.svg"), join(media, "mark.svg")),
  cp(join(repo, "assets", "demo", "blindspot-walkthrough.mp4"), join(media, "walkthrough.mp4")),
  cp(join(repo, "assets", "demo", "blindspot-walkthrough.png"), join(media, "walkthrough.png")),
]);
