import assert from "node:assert/strict";
import { test } from "node:test";
import worker from "./worker.mjs";

const url = "https://blindspot.amoghastagi.dev/media/walkthrough.mp4";
const bytes = "0123456789";
const env = {
  ASSETS: {
    fetch(request) {
      assert.equal(request.headers.has("range"), false);
      const headers = { "content-type": "video/mp4", etag: '"walkthrough"', "content-length": "10" };
      return new Response(request.method === "HEAD" ? null : bytes, { headers });
    },
  },
};

test("serves the initial probe, a suffix, and a seek range", async () => {
  for (const [range, body, contentRange] of [
    ["bytes=0-1", "01", "bytes 0-1/10"],
    ["bytes=-3", "789", "bytes 7-9/10"],
    ["bytes=6-", "6789", "bytes 6-9/10"],
    ["bytes=8-12", "89", "bytes 8-9/10"],
  ]) {
    const response = await worker.fetch(new Request(url, { headers: { range } }), env);
    assert.equal(response.status, 206);
    assert.equal(response.headers.get("content-range"), contentRange);
    assert.equal(response.headers.get("content-length"), String(body.length));
    assert.equal(response.headers.get("accept-ranges"), "bytes");
    assert.equal(await response.text(), body);
  }
});

test("rejects an unsatisfiable range and supplies the full size", async () => {
  const response = await worker.fetch(new Request(url, { headers: { range: "bytes=12-" } }), env);
  assert.equal(response.status, 416);
  assert.equal(response.headers.get("content-range"), "bytes */10");
});

test("serves the full representation after a stale If-Range validator", async () => {
  const response = await worker.fetch(new Request(url, {
    headers: { range: "bytes=0-1", "if-range": '"stale"' },
  }), env);
  assert.equal(response.status, 200);
  assert.equal(await response.text(), bytes);
});

test("advertises byte support on a normal HEAD request", async () => {
  const response = await worker.fetch(new Request(url, { method: "HEAD" }), env);
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("accept-ranges"), "bytes");
  assert.equal(response.headers.get("content-length"), "10");
  assert.equal(await response.text(), "");
});
