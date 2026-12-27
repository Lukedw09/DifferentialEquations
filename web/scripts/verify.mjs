import { createServer } from "node:http";
import { readFile, mkdir, stat } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import puppeteer from "puppeteer-core";

const root = fileURLToPath(new URL("../dist", import.meta.url));
const artifacts = "/opt/cursor/artifacts";
const chrome = process.env.CHROME_PATH || "/usr/bin/google-chrome";

const mime = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".json": "application/json",
  ".ico": "image/x-icon",
  ".woff2": "font/woff2",
};

function startServer() {
  const server = createServer(async (req, res) => {
    try {
      const url = new URL(req.url || "/", "http://127.0.0.1");
      let rel = decodeURIComponent(url.pathname);
      if (rel === "/") rel = "/index.html";
      const file = normalize(join(root, rel));
      if (!file.startsWith(root)) {
        res.writeHead(403);
        res.end();
        return;
      }
      const data = await readFile(file);
      res.writeHead(200, { "content-type": mime[extname(file)] || "application/octet-stream" });
      res.end(data);
    } catch {
      res.writeHead(404);
      res.end("not found");
    }
  });
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

async function overflow(page) {
  return page.evaluate(() => {
    const doc = document.documentElement;
    const body = document.body;
    return {
      doc: doc.scrollWidth - doc.clientWidth,
      body: body.scrollWidth - body.clientWidth,
      inner: window.innerWidth,
    };
  });
}

async function clickCanvas(page, selector) {
  await page.$eval(selector, (el) => el.scrollIntoView({ block: "center", inline: "nearest" }));
  await new Promise((r) => setTimeout(r, 80));
  const box = await page.$eval(selector, (el) => {
    const r = el.getBoundingClientRect();
    return { x: r.left + r.width * 0.62, y: r.top + r.height * 0.48, w: r.width, h: r.height };
  });
  if (box.w < 40 || box.h < 40) throw new Error(`${selector} is too small: ${box.w}x${box.h}`);
  await page.mouse.click(box.x, box.y);
}

async function runViewport(browser, port, width, height, tag) {
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (err) => errors.push(String(err)));
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(msg.text());
  });
  page.on("response", (res) => {
    if (res.status() >= 400) errors.push(`${res.status()} ${res.url()}`);
  });
  await page.setViewport({ width, height, deviceScaleFactor: 1 });
  await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: "networkidle0" });
  await page.waitForSelector("#df-canvas");
  await new Promise((r) => setTimeout(r, 250));

  const shots = [];

  // Direction field
  await page.click('.tab[data-tab="direction"]');
  await new Promise((r) => setTimeout(r, 200));
  const dfBefore = await page.$eval("#df-status", (el) => el.textContent || "");
  await clickCanvas(page, "#df-canvas");
  await new Promise((r) => setTimeout(r, 150));
  const dfAfter = await page.$eval("#df-status", (el) => el.textContent || "");
  if (!/Curve from/.test(dfAfter)) {
    throw new Error(`${tag} direction click did not trace a curve. Status: ${dfAfter} (before: ${dfBefore})`);
  }
  let ov = await overflow(page);
  if (ov.doc > 1 || ov.body > 1) throw new Error(`${tag} direction overflow ${JSON.stringify(ov)}`);
  await page.$eval("#df-canvas", (el) => el.scrollIntoView({ block: "center" }));
  const dfShot = join(artifacts, `direction-${tag}.png`);
  await page.screenshot({ path: dfShot, fullPage: false });
  shots.push(dfShot);

  // Phase plane
  await page.click('.tab[data-tab="phase"]');
  await page.waitForSelector("#pp-canvas");
  await new Promise((r) => setTimeout(r, 250));
  await clickCanvas(page, "#pp-canvas");
  await new Promise((r) => setTimeout(r, 150));
  const ppAfter = await page.$eval("#pp-status", (el) => el.textContent || "");
  if (!/Trajectory from/.test(ppAfter)) {
    throw new Error(`${tag} phase click did not drop a trajectory. Status: ${ppAfter}`);
  }
  ov = await overflow(page);
  if (ov.doc > 1 || ov.body > 1) throw new Error(`${tag} phase overflow ${JSON.stringify(ov)}`);
  await page.$eval("#pp-canvas", (el) => el.scrollIntoView({ block: "center" }));
  const ppShot = join(artifacts, `phase-${tag}.png`);
  await page.screenshot({ path: ppShot, fullPage: false });
  shots.push(ppShot);

  // ODE methods
  await page.click('.tab[data-tab="methods"]');
  await page.waitForSelector("#sm-canvas");
  await new Promise((r) => setTimeout(r, 250));
  await clickCanvas(page, "#sm-canvas");
  await new Promise((r) => setTimeout(r, 150));
  const query = await page.$eval("#sm-query", (el) => el.value);
  if (!query) throw new Error(`${tag} methods click did not fill query t`);
  const summary = await page.$eval("#sm-summary", (el) => el.textContent || "");
  if (!/Improved Euler/.test(summary) || !/RK4/.test(summary)) {
    throw new Error(`${tag} methods summary missing solvers: ${summary}`);
  }
  ov = await overflow(page);
  if (ov.doc > 1 || ov.body > 1) throw new Error(`${tag} methods overflow ${JSON.stringify(ov)}`);
  await page.$eval("#sm-canvas", (el) => el.scrollIntoView({ block: "center" }));
  const smShot = join(artifacts, `methods-${tag}.png`);
  await page.screenshot({ path: smShot, fullPage: false });
  shots.push(smShot);

  if (errors.length) {
    throw new Error(`${tag} console errors:\n${errors.join("\n")}`);
  }
  await page.close();
  return shots;
}

await mkdir(artifacts, { recursive: true });
await stat(join(root, "index.html"));
const { server, port } = await startServer();
const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: true,
  args: ["--no-sandbox", "--disable-gpu", "--window-size=1440,900"],
});

try {
  const desktop = await runViewport(browser, port, 1440, 900, "1440");
  const mobile = await runViewport(browser, port, 390, 844, "390");
  console.log(JSON.stringify({ ok: true, desktop, mobile }, null, 2));
} finally {
  await browser.close();
  server.close();
}
