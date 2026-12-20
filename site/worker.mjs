// Safari requests byte ranges to start and seek in the walkthrough.
// Cloudflare's static asset binding serves the full file.
export default {
  async fetch(request, env) {
    const requestHeaders = new Headers(request.headers);
    requestHeaders.delete("range");
    requestHeaders.delete("if-range");
    const range = request.method === "GET"
      ? /^bytes=(\d*)-(\d*)$/i.exec(request.headers.get("range") ?? "")
      : null;

    if (range) requestHeaders.set("accept-encoding", "identity");
    const asset = await env.ASSETS.fetch(new Request(request, { headers: requestHeaders }));
    const headers = new Headers(asset.headers);
    headers.set("accept-ranges", "bytes");

    const ifRange = request.headers.get("if-range");
    if (
      !range ||
      !(range[1] || range[2]) ||
      asset.status !== 200 ||
      (ifRange && ifRange !== headers.get("etag") && ifRange !== headers.get("last-modified"))
    ) {
      return new Response(asset.body, { status: asset.status, headers });
    }

    const data = await asset.arrayBuffer();
    const size = data.byteLength;
    const start = range[1] ? Number(range[1]) : Math.max(0, size - Number(range[2]));
    const end = range[1] && range[2] ? Math.min(Number(range[2]), size - 1) : size - 1;

    if (start >= size || start > end) {
      return new Response(null, {
        status: 416,
        headers: { "accept-ranges": "bytes", "content-range": 'bytes */' + size },
      });
    }

    headers.delete("content-encoding");
    headers.set("content-range", 'bytes ' + start + '-' + end + '/' + size);
    headers.set("content-length", String(end - start + 1));
    return new Response(data.slice(start, end + 1), { status: 206, headers });
  },
};
