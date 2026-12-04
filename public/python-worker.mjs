import { loadPyodide } from "./vendor/pyodide/pyodide.mjs";

let runtime;
function startPython() {
  if (!runtime) {
    runtime = (async () => {
      const files = ["neuroroute.py", "browser_engine.py", "inference-data.json"];
      const source = Promise.all(files.map(async file => {
        const response = await fetch(new URL(file, import.meta.url));
        if (!response.ok) throw new Error("Unable to load " + file);
        return [file, await response.text()];
      }));
      const [python, data] = await Promise.all([
        loadPyodide({ indexURL: new URL("./vendor/pyodide/", import.meta.url).href }),
        source,
      ]);
      for (const [file, content] of data) python.FS.writeFile(file, content);
      python.runPython("from browser_engine import run_request, run_benchmark");
      self.postMessage({ kind: "ready" });
      return {
        run: python.globals.get("run_request"),
        benchmark: python.globals.get("run_benchmark"),
      };
    })().catch(error => {
      runtime = null;
      throw error;
    });
  }
  return runtime;
}

async function draftWithGemini(prompt, timeoutMs) {
  const response = await fetch(new URL("./api/gemini", import.meta.url), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, timeoutMs }),
    signal: AbortSignal.timeout(Math.ceil(timeoutMs)),
  });
  if (!response.ok) throw new Error("Gemini request failed.");
  return response.text();
}

self.addEventListener("message", async ({ data: { id, task, options, observe } }) => {
  try {
    const python = await startPython();
    const payload = JSON.stringify(options, (_, value) =>
      ArrayBuffer.isView(value) ? Array.from(value) : value);
    const result = task === "run"
      ? await python.run(payload, observe ? state => self.postMessage({ id, kind: "update", state: JSON.parse(state) }) : null, draftWithGemini)
      : await python.benchmark(payload, (completed, total) => self.postMessage({ id, kind: "progress", completed, total }));
    self.postMessage({ id, kind: "result", result: JSON.parse(result) });
  } catch (error) {
    self.postMessage({ id, kind: "error", message: error.message || "Python execution failed." });
  }
});
