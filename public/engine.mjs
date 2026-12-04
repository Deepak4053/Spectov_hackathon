const catalogResponse = await fetch(new URL("./inference-data.json", import.meta.url));
if (!catalogResponse.ok) throw new Error("Unable to load the NeuroRoute catalog.");
const catalog = await catalogResponse.json();
export const COMPONENTS = catalog.components;
export const presets = catalog.presets;

let worker;
let ready = false;
let nextId = 0;
const pending = new Map();

function connection() {
  if (worker) return worker;
  worker = new Worker(new URL("./python-worker.mjs", import.meta.url), { type: "module" });
  worker.addEventListener("message", ({ data }) => {
    if (data.kind === "ready") {
      ready = true;
      return;
    }
    const request = pending.get(data.id);
    if (!request) return;
    if (data.kind === "update" || data.kind === "progress") {
      request.observe?.(data);
      return;
    }
    pending.delete(data.id);
    if (data.kind === "error") request.reject(new Error(data.message));
    else request.resolve(data.result);
  });
  worker.addEventListener("error", () => {
    for (const request of pending.values()) request.reject(new Error("Unable to start the local Python engine. Try running again."));
    pending.clear();
    worker.terminate();
    worker = null;
    ready = false;
  });
  return worker;
}

function execute(task, options, observe) {
  return new Promise((resolve, reject) => {
    const id = ++nextId;
    const channel = connection();
    pending.set(id, { resolve, reject, observe });
    try {
      channel.postMessage({ id, task, options, observe: Boolean(observe) });
    } catch (error) {
      pending.delete(id);
      reject(error);
    }
  });
}

export const pythonReady = () => ready;
export const createHistory = () => ({});

export async function runInference({ onUpdate, history, ...options }) {
  const result = await execute("run", { ...options, history: history ?? null },
    onUpdate ? message => onUpdate(message.state) : null);
  if (history) Object.assign(history, result.history);
  return result.run;
}

export function benchmark({ attachments, repeats = 21, onProgress }) {
  return execute("benchmark", { attachments, repeats }, message => onProgress?.(message.completed, message.total));
}
