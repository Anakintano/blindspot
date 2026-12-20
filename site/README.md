# Blindspot website

The site is maintained here and served from [blindspot.amoghastagi.dev](https://blindspot.amoghastagi.dev/). It uses the same walkthrough assets as the project README.

Build the static site from the repository root.

    node site/build.mjs

The output is in site/dist. Deploy from an authenticated Cloudflare account with access to the amoghastagi.dev zone.

    cd site
    npx wrangler deploy
