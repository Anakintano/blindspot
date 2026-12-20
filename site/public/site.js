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
