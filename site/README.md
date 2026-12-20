# Blindspot website

The site is maintained here and served from [blindspot.amoghastagi.dev](https://blindspot.amoghastagi.dev/). It uses the same walkthrough assets as the project README.

Build the static site from the repository root.

    node site/build.mjs

The output is in site/dist. Deploy from an authenticated Cloudflare account with access to the amoghastagi.dev zone.

    cd site
    npx wrangler deploy

## Architecture diagram

The website inlines the SVG from `site/architecture` so its module links work without loading a third-party renderer. When the checked-in Mermaid source changes, regenerate the SVG with Mermaid CLI and rebuild.

    npx --yes @mermaid-js/mermaid-cli@12.2.0 -i site/architecture/blindspot.mmd -o site/architecture/blindspot.svg -c site/architecture/mermaid.json -b transparent --svgId blindspot-diagram
    node site/build.mjs
