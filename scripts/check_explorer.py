"""Exhaust the standalone report controls offline and verify all displayed contrasts."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
from playwright.sync_api import expect, sync_playwright
from scipy.stats import t

from scripts.dashboard_qa import accessibility
from scripts.explorer import POLICIES, STUDIES, render
from scripts.verify_results import check, read


def compare(root: Path, rows: list[dict]):
    for key in STUDIES:
        directory = root / key
        cfg = read(directory / "config.json")
        records = [
            read(directory / "acquisition" / f"seed-{s}.json")["models"] for s in cfg["seeds"]
        ]
        n = len(records)
        for row in (r for r in rows if r["key"] == key):
            metric = ["worst", "overall"][row["metric"]]

            def scores(policy, budget=row["budget"], field=metric, runs=records):
                return 100 * np.array([s[f"{policy}_{budget}"][field] for s in runs])

            reference = scores(row["base"])
            check(tuple(cell[0] for cell in row["cells"]) == POLICIES, "unexpected policies")
            selected = scores(row["selected"])
            check(len(row["pairs"]) == n)
            for i, (seed, a, b, delta) in enumerate(row["pairs"]):
                check(int(seed) == cfg["seeds"][i])
                np.testing.assert_allclose(
                    [
                        float(a.strip("%")),
                        float(b.strip("%")),
                        float(delta.replace("−", "-").removesuffix(" pp")),
                    ],
                    [selected[i], reference[i], selected[i] - reference[i]],
                    atol=0.0050001,
                    rtol=0,
                )
            for policy, rate, text in row["cells"]:
                x = scores(policy)
                check(abs(float(rate.strip("%")) - x.mean()) <= 0.0050001, "mean")
                if policy == row["base"]:
                    check(text == "Reference")
                    continue
                d = x - reference
                margin = t.ppf(0.975, n - 1) * np.std(d, ddof=1) / np.sqrt(n)
                numbers = text.replace("−", "-").replace("[", "").replace("]", "").replace(",", "")
                displayed = list(map(float, numbers.split()))
                np.testing.assert_allclose(
                    displayed,
                    [d.mean(), d.mean() - margin, d.mean() + margin],
                    atol=0.0050001,
                    rtol=0,
                )


def run(root: Path):
    path = root / "explorer.html"
    generated = render(root)
    check(generated == path.read_text(encoding="utf-8"), "rebuild the explorer")
    errors = []
    with sync_playwright() as tool:
        browser = tool.chromium.launch()
        page = browser.new_page(viewport={"width": 728, "height": 850})
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on(
            "request",
            lambda req: errors.append(req.url) if req.url.startswith(("http:", "https:")) else None,
        )
        page.route("http://**/*", lambda route: route.abort())
        page.route("https://**/*", lambda route: route.abort())
        page.goto(path.resolve().as_uri())
        expect(page.locator("#chart button")).to_have_count(8)
        if root.resolve() == Path("results").resolve():
            expect(page.locator("[data-policy=failure]")).to_contain_text("+12.63 [+9.57, +15.69]")
        page.locator("#base").select_option("entropy")
        if root.resolve() == Path("results").resolve():
            expect(page.locator("[data-policy=failure]")).to_contain_text("+0.55 [−2.28, +3.37]")
        page.locator("[data-policy=badge]").focus()
        page.keyboard.press("Enter")
        expect(page.locator("#rows tr")).to_have_count(10)
        expect(page.locator("#rows")).to_be_visible()
        page.locator("#study").select_option("clinc150")
        expect(page.locator("#rows tr")).to_have_count(5)
        expect(page.locator("#caption")).to_contain_text("BADGE vs Entropy")
        for width, mode in [(728, "light"), (360, "dark"), (320, "light")]:
            page.set_viewport_size({"width": width, "height": 920})
            page.emulate_media(color_scheme=mode)
            issues = accessibility(page)
            check(not issues, f"{width} accessibility {issues}")
            check(
                page.evaluate("document.documentElement.scrollWidth<=innerWidth"),
                f"{width} overflow",
            )
        choices = list(itertools.product(STUDIES, [0, 1], [32, 128, 512], POLICIES))
        rows = page.evaluate(
            """choices => {
          const set = (id,v) => { document.getElementById(id).value = String(v) };
          return choices.map(([key, metric, budget,base])=>{
            set("study",key);set("metric",metric);set("budget",budget);set("base",base);
            document.getElementById("base").dispatchEvent(new Event("change"));
            const buttons=[...document.querySelectorAll("#chart button")];
            if(document.documentElement.scrollWidth > innerWidth || buttons.some(b=>b.scrollWidth>b.clientWidth+1))
              throw Error("mobile overflow in "+[key, metric,budget,base].join("/"));
            const selected=document.querySelector("#chart [aria-pressed=true]").dataset.policy;
            const pairs=Array.from(document.querySelectorAll("#rows tr"),r=>Array.from(r.cells,c=>c.textContent));
            return {key,metric,budget,base,selected,pairs,cells:buttons.map(b=>[b.dataset.policy,b.children[1].textContent,b.lastElementChild.textContent])};
          });
        }""",
            choices,
        )
        browser.close()
    check(not errors, str(errors))
    compare(root, rows)
    print(
        f"{len(rows)} views, {len(rows) * len(POLICIES)} policy rows, "
        f"{sum(len(r['pairs']) for r in rows)} seed pairs verified, no network or axe findings"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=Path("results"))
    run(cli.parse_args().results)
