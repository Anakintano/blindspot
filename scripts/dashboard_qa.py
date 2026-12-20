"""Headless interaction tests for the built UI using a real short-lived loopback application."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from playwright.sync_api import Page, expect, sync_playwright

from blindspot.storage import Store
from scripts.loopback import server


def capture(page: Page, path: Path):
    page.evaluate("document.fonts.ready")
    page.screenshot(path=path, animations="disabled", full_page=False)
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), (
        "uncontained horizontal overflow"
    )


def accessibility(page: Page):
    path = Path("frontend/node_modules/axe-core/axe.min.js")
    if not path.is_file():
        raise RuntimeError("run npm ci in frontend before this check")
    page.evaluate(path.read_text())
    return page.evaluate("""async () => (await axe.run(document,{runOnly:{type:'tag',
        values:['wcag2a','wcag2aa','wcag21aa','wcag22aa']}})).violations.map(v=>[v.id,v.nodes.length,v.nodes[0].target,v.nodes[0].failureSummary])""")


def button(page: Page, name: str):
    return page.get_by_role("button", name=name, exact=True)


def run(directory: Path, waterbirds: bool, shots_only: bool):
    directory.mkdir(exist_ok=True, parents=True)
    findings = {}
    with TemporaryDirectory() as temp, sync_playwright() as p:
        work = Path(temp)
        store = Store(work / "app")
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
        page.set_default_timeout(6000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        with server(store) as url:
            page.goto(url)
            expect(button(page, "Load synthetic demo")).to_be_visible()
            capture(page, directory / "empty.png")
            button(page, "Load synthetic demo").click()
            expect(page.get_by_role("status")).to_contain_text("Computing synthetic audits")
            expect(page.get_by_role("heading", name="Audit overview")).to_be_visible()
            capture(page, directory / "demo.png")
            findings["demo"] = accessibility(page)
            if waterbirds:
                from benchmarks.dashboard import load_waterbirds

                run_id = load_waterbirds(
                    store, Path("experiments/waterbirds.json"), Path(".local/data"), 11
                )
                page.reload()
                page.get_by_label("Active run").select_option(run_id)
                expect(page.get_by_text("Waterbirds v1.0", exact=False).first).to_be_visible()
                ref = json.loads(Path("results/waterbirds/audit/seed-11.json").read_text())
                assert [r["status"] for r in store.snapshot(run_id)["slices"]] == [
                    r["status"] for r in ref["discovery"]["aware"]["confirmation"]
                ]
            page.locator(".stats").click()
            capture(page, directory / "overview.png")
            findings["overview"] = accessibility(page)
            button(page, "Use dark theme").click()
            capture(page, directory / "dark.png")
            findings["dark"] = accessibility(page)
            button(page, "Use light theme").click()
            page.set_viewport_size({"width": 390, "height": 844})
            capture(page, directory / "mobile.png")
            findings["mobile"] = accessibility(page)
            button(page, "Open navigation").click()
            expect(button(page, "Reports")).to_be_visible()
            assert button(page, "Reports").bounding_box()["height"] >= 44
            assert (
                page.evaluate(
                    "getComputedStyle(document.querySelector('nav button')).transitionDuration"
                )
                == "0s"
            )
            page.keyboard.press("Escape")
            expect(button(page, "Open navigation")).to_be_focused()
            page.set_viewport_size({"width": 1440, "height": 900})
            if not shots_only:
                exercise(page, directory, findings, work)
        browser.close()
        print(json.dumps(findings, indent=2))
        (directory / "accessibility.json").write_text(json.dumps(findings, indent=2) + "\n")
        assert not errors, errors
        assert not any(findings.values()), "inspect accessibility.json"


def exercise(page: Page, directory: Path, findings: dict, work: Path):
    page.keyboard.press("Tab")
    button(page, "View all").focus()
    assert page.evaluate("getComputedStyle(document.activeElement).outlineStyle!=='none'")
    page.keyboard.press("Enter")
    expect(page.get_by_role("heading", name="Failure discovery")).to_be_visible()
    page.get_by_label("Validation status").select_option("confirmed")
    expect(page.locator("table tbody tr").first).to_be_visible()
    button(page, "Sort by Error rate").click()
    capture(page, directory / "slices.png")
    page.locator("table .link-row").first.click()
    expect(page.get_by_role("dialog")).to_be_visible()
    findings["modal"] = accessibility(page)
    page.locator(".examples button").first.click()
    expect(page.get_by_role("heading", name="Sample details")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.get_by_role("dialog")).not_to_be_visible()
    page.locator("table .link-row").first.click()
    page.get_by_role("button", name="Inspect ", exact=False).first.click()
    expect(page.get_by_role("heading", name="Sample inspector")).to_be_visible()
    page.get_by_label("Outcome").select_option("errors")
    page.get_by_label("Search sample ID or input").fill("never-matches-an-id")
    button(page, "Reset filters").click()
    button(page, "Next page").click()
    expect(button(page, "Previous page")).to_be_enabled()
    findings["samples"] = accessibility(page)
    button(page, "Embeddings").click()
    button(page, "Outcome").click()
    page.get_by_label("Select sample").select_option(index=1)
    button(page, "Zoom in on selection").click()
    expect(button(page, "Zoom out")).to_be_enabled()
    button(page, "Reset zoom").click()
    capture(page, directory / "explorer.png")
    findings["explorer"] = accessibility(page)
    button(page, "Calibration").click()
    expect(page.get_by_role("heading", name="Reliability bins")).to_be_visible()
    capture(page, directory / "calibration.png")
    findings["calibration"] = accessibility(page)
    button(page, "Active learning").click()
    page.get_by_label("Acquisition strategy").select_option("failure")
    page.get_by_label("Labeling budget").fill("19")
    button(page, "Generate queue").click()
    expect(page.get_by_text("19 ranked", exact=False)).to_be_visible()
    page.locator("table tbody button").first.click()
    expect(page.get_by_role("heading", name="Unlabeled sample")).to_be_visible()
    page.keyboard.press("Escape")
    with page.expect_download() as download:
        page.get_by_role("link", name="Export CSV").click()
    assert len(download.value.path().read_text().splitlines()) == 20
    capture(page, directory / "queue.png")
    findings["queue"] = accessibility(page)
    button(page, "Compare models").click()
    expect(page.get_by_role("heading", name="Matched performance")).to_be_visible()
    expect(page.get_by_text("Worst supported reference slice", exact=True)).to_be_visible()
    capture(page, directory / "comparison.png")
    findings["comparison"] = accessibility(page)
    button(page, "Reports").click()
    for label in ["Download JSON", "Download HTML"]:
        with page.expect_download() as dl:
            page.get_by_role("link", name=label).click()
        content = dl.value.path().read_text()
        if label.endswith("JSON"):
            assert len(json.loads(content)["queue"]) == 19
        else:
            assert "95% Wilson" in content
    findings["reports"] = accessibility(page)
    button(page, "New audit").click()
    page.get_by_label("Prediction archive").set_input_files(
        {"name": "bad.npz", "buffer": b"broken", "mimeType": "application/octet-stream"}
    )
    page.get_by_label("Unique run ID").fill("typed-text")
    page.get_by_label("Model name").fill("A long but valid model name for render testing")
    page.get_by_label("Dataset name").fill(
        "A single string longer than a narrow screen would otherwise allow " * 2
    )
    page.get_by_role("combobox", name="Task", exact=True).select_option("text_classification")
    page.get_by_role("combobox", name="Project", exact=True).select_option("sensor-demo")
    button(page, "Import and run audit").click()
    expect(page.get_by_role("alert")).to_be_visible()
    capture(page, directory / "import-error.png")
    findings["import"] = accessibility(page)
    path = work / "test.npz"
    rng = np.random.default_rng(2)
    n = 310
    np.savez_compressed(
        path,
        ids=np.array([str(i) for i in range(n)]),
        embeddings=rng.normal(size=(n, 8)),
        logits=rng.normal(size=(n, 2)),
        labels=rng.integers(0, 2, n),
        metadata=np.asarray([json.dumps({"input": "Sample " + str(i)}) for i in range(n)]),
    )
    page.get_by_label("Prediction archive").set_input_files(path)
    button(page, "Import and run audit").click()
    expect(page.get_by_role("heading", name="Audit overview")).to_be_visible()
    expect(page.get_by_label("Active run")).to_have_value("typed-text")
    page.set_viewport_size({"width": 390, "height": 844})
    capture(page, directory / "mobile-long.png")
    button(page, "Open navigation").click()
    button(page, "Active learning").click()
    expect(page.get_by_text("No unlabeled pool")).to_be_visible()
    page.set_viewport_size({"width": 1440, "height": 900})
    button(page, "Compare models").click()
    expect(page.get_by_role("alert")).to_be_visible()
    page.get_by_label("Active run").select_option("sensor-original")
    expect(page.get_by_role("heading", name="Audit overview")).to_be_visible()
    button(page, "Samples").click()
    page.get_by_label("Outcome").select_option("errors")
    page.locator("table tbody button").first.click()
    expect(page.locator("dialog img")).to_be_visible()
    capture(page, directory / "sensor-details.png")
    page.keyboard.press("Escape")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path(".local/ui"))
    cli.add_argument("--waterbirds", action="store_true")
    cli.add_argument("--shots-only", action="store_true")
    args = cli.parse_args()
    run(args.output, args.waterbirds, args.shots_only)
