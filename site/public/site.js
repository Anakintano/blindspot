const video = document.querySelector("#walkthrough");
const videoError = document.querySelector("#video-error");
const playLink = document.querySelector("[data-play]");

playLink.addEventListener("click", () => {
  video.play().catch(() => {
    if (video.error) videoError.hidden = false;
  });
});

video.addEventListener("error", () => {
  videoError.hidden = false;
});

const metrics = document.querySelectorAll('input[name="metric"]');
const rows = document.querySelectorAll(".bar-row");
const ticks = document.querySelectorAll(".axis span");
const metricStatus = document.querySelector("#chart-metric");

function updateChart(metric) {
  const maximum = metric === "worst" ? 50 : 100;
  rows.forEach((row) => {
    const value = row.dataset[metric];
    row.querySelector("strong").textContent = value + "%";
    row.style.setProperty("--score", (100 * Number(value)) / maximum + "%");
  });
  ticks.forEach((tick, index) => {
    tick.textContent = (maximum / (ticks.length - 1)) * index + "%";
  });
  metricStatus.textContent =
    metric === "worst" ? "Showing worst-group accuracy." : "Showing overall accuracy.";
}

metrics.forEach((input) => {
  input.addEventListener("change", () => updateChart(input.value));
});

updateChart(document.querySelector('input[name="metric"]:checked').value);

const copyButton = document.querySelector("#copy-commands");
const commands = document.querySelector("#commands");
const copyStatus = document.querySelector("#copy-status");
let reset;

copyButton.hidden = false;
copyButton.addEventListener("click", async () => {
  clearTimeout(reset);
  try {
    await navigator.clipboard.writeText(commands.textContent);
    copyButton.textContent = "Copied";
    copyStatus.textContent = "Commands copied.";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(commands);
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    copyButton.textContent = "Text selected";
    copyStatus.textContent = "Commands selected. Use your device’s copy shortcut.";
  }
  reset = setTimeout(() => {
    copyButton.textContent = "Copy commands";
  }, 3000);
});

const viewport = document.querySelector("#diagram-viewport");
const diagram = document.querySelector("#blindspot-diagram");
const diagramTools = document.querySelector("#diagram-tools");
const zoomOut = diagramTools.querySelector('[data-diagram-zoom="out"]');
const zoomIn = diagramTools.querySelector('[data-diagram-zoom="in"]');
const scaleOutput = document.querySelector("#diagram-scale");

if (diagram) {
  const naturalWidth = diagram.viewBox.baseVal.width;
  const maxScale = 2;
  let scale = null;

  const fitScale = () => Math.min(1, viewport.clientWidth / naturalWidth);
  const currentScale = () => Math.max(fitScale(), scale ?? 0);

  function renderDiagram() {
    const current = currentScale();
    diagram.style.width = scale === null
      ? "min(100%, " + naturalWidth + "px)"
      : (current * naturalWidth) + "px";
    scaleOutput.value = Math.round(current * 100) + "%";
    zoomOut.disabled = current <= fitScale();
    zoomIn.disabled = current >= maxScale;
  }

  diagramTools.hidden = false;
  diagramTools.addEventListener("click", (event) => {
    const action = event.target.closest("button")?.dataset.diagramZoom;
    if (!action) return;

    const before = currentScale();
    const centerX = viewport.getBoundingClientRect().left + viewport.clientWidth / 2
      - diagram.getBoundingClientRect().left;
    const top = viewport.scrollTop;
    if (action === "fit") scale = null;
    if (action === "actual") scale = 1;
    if (action === "in") scale = Math.min(maxScale, before * 1.4);
    if (action === "out") scale = before / 1.4 <= fitScale() ? null : before / 1.4;
    renderDiagram();

    const ratio = currentScale() / before;
    viewport.scrollLeft = centerX * ratio - viewport.clientWidth / 2;
    viewport.scrollTop = top * ratio;
  });

  new ResizeObserver(() => requestAnimationFrame(renderDiagram)).observe(viewport);
  renderDiagram();

  // Leave touch scrolling and source links to the browser.
  let drag;
  viewport.addEventListener("pointerdown", (event) => {
    if (event.pointerType !== "mouse" || event.button !== 0 || event.target.closest("a")) return;
    // Keep the native scrollbars draggable.
    if (event.clientX >= viewport.getBoundingClientRect().left + viewport.clientWidth
      || event.clientY >= viewport.getBoundingClientRect().top + viewport.clientHeight) return;
    drag = {
      x: event.clientX,
      y: event.clientY,
      left: viewport.scrollLeft,
      top: viewport.scrollTop,
    };
    viewport.setPointerCapture(event.pointerId);
    viewport.classList.add("is-dragging");
  });

  viewport.addEventListener("pointermove", (event) => {
    if (!drag) return;
    viewport.scrollLeft = drag.left + drag.x - event.clientX;
    viewport.scrollTop = drag.top + drag.y - event.clientY;
  });

  viewport.addEventListener("lostpointercapture", () => {
    drag = null;
    viewport.classList.remove("is-dragging");
  });
}
