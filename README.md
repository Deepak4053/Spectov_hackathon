# NeuroRoute

NeuroRoute is an adaptive inference workbench for teams building internal knowledge assistants and tool-using AI workflows. It builds an inference graph from request features, checks the resulting evidence, and extends the graph when a first pass falls short. The browser demo and benchmark use zero API calls. Node.js runs the local server, CLI benchmark, tests, and optional Gemini adapter.

## Run it

Requires Node.js 20 or newer. Extract the archive, open a terminal in the project directory, and run:

```sh
npm start
```

Open http://localhost:3000. Run `npm test` for tests or `npm run benchmark` for a terminal comparison. Add `-- --json` to the benchmark command for machine-readable output. The browser Benchmark tab can export a CSV.

## Deploy to GitHub Pages

1. Push this folder to your public GitHub repository on the `main` branch.
2. In the repository, open **Settings → Pages**. Under **Build and deployment**, set **Source** to **GitHub Actions**.
3. Open **Actions → Deploy NeuroRoute to GitHub Pages → Run workflow** on `main`. Once it succeeds, copy the deployment URL from **Settings → Pages**.

The manual workflow runs the tests and publishes the API-free workbench with its media samples. The optional Gemini fallback runs through the local Node server.

## Two-minute judge demo

1. Click **Fast path**. Show the estimator and local responder answer a simple question using 3 compute units (CU).
2. On the same request, click **Compare pipelines**. Show both answers, stop decisions, stage lists, and measured compute. Each pipeline receives the same prompt and budget.
3. Click **Escalation**. The first lookup lacks evidence. The graph grows, finds the 365-day enterprise audit policy in the handbook appendix, and verifies it.
4. Click **Budget stop**. The same question reaches the 12 CU limit before expanded retrieval fits. The graph shows the skipped stage and stop decision.
5. Run **Benchmark** to show the 26-case evaluation. Use **Export CSV** for the full comparison.

For a conversational example, click **Ask a follow-up**. Pick a plan and check that the cited refund policy matches your reply.

A one-sentence pitch: “NeuroRoute turns inference into a per-request execution graph, so straightforward requests stop early and uncertain requests spend their budget on the evidence they need.”

## Architecture

```mermaid
flowchart TD
  I[Text and optional media] --> E[Complexity estimator]
  E --> P[Budgeted DAG]
  P --> T[Selected tools and local response]
  T --> V{Evidence gate}
  V -->|Sufficient| A[Accept]
  V -->|Ambiguous or high stakes| S[Clarify or safe stop]
  V -->|Handbook coverage too low| D[Expand index and verify again]
  V -->|Eligible general prompt and opt-in| G[One optional Gemini draft]
  V -->|Budget or evidence exhausted| B[Abstain]
```

| Component | Implementation |
| --- | --- |
| Complexity estimation | Rules detect handbook terms, math expressions, uploaded modalities, and high-stakes wording. |
| Retrieval | BM25 over a fictional Northstar workspace handbook. The expanded index includes the appendices. |
| Calculator | A bounded arithmetic parser supports precedence, powers, and common percentage syntax. |
| Vision and audio | Browser decoding followed by pixel grouping, dimensions, duration, and first-channel zero-crossing measurements. |
| Local responder | Small curated fact bank and deterministic composition over tool results. |
| Verifier | Checks grounded text against cited facts, replays arithmetic, and makes explicit stop decisions. |
| Runtime adaptation | A session-local exponentially weighted moving average of successful stage times feeds deadline checks on future runs. |
| Gemini | Optional, one call for eligible general questions that the local responder cannot answer. |

## Evaluation

The bundled suite contains **26 curated requests**. Both policies use the same components and answer checks. The fixed baseline invokes the full handbook index, calculator, media analyzer, local responder, and verifier on every request. A held-out general-purpose quality evaluation is outside the scope of this prototype.

In the verified CLI run, both passed **26/26** and used **zero API calls**. Adaptive averaged **7.85 CU** per case and fixed averaged **15.00 CU**, a **47.7% reduction**. Compute units use the component weights in `dist/engine.mjs` and approximate relative work. Engine latency is measured with a monotonic clock, after preparing the fixtures. The benchmark alternates run order and uses 21 timing samples per case. Timing varies by device, browser, and warm-up. Report the currently measured latency when presenting.

The confidence display is a heuristic evidence score. The fast-path confidence setting controls when a local draft can skip verification. Media support covers low-level measurements. The local text responder covers its bundled fact bank and handbook.

## Technology and data

The interface uses HTML, CSS, JavaScript modules, Canvas, and Web Audio. The inference engine uses BM25 retrieval, a restricted arithmetic parser, deterministic response composition, and evidence checks. The fictional Northstar handbook, reference prompts, and bundled media samples are included in the project. DM Sans and Space Grotesk are distributed with their included open font licenses. Google Gemini is an optional remote draft provider for the local Node server.

For example, an internal IT help desk could answer a routine policy lookup quickly and spend extra compute only when its first source fails to support an answer. The curated suite demonstrates this behavior for a small handbook and a handful of numerical, media, and safe-stop tasks.

## Optional Gemini fallback

Set `GEMINI_API_KEY` in your local terminal or secret store, then start the app. Optionally set `GEMINI_MODEL` to a model available to your Google AI Studio account. The default is `gemini-2.5-flash-lite`.

```sh
GEMINI_API_KEY='your-local-key' npm start
```

Open Routing settings and enable **Allow one Gemini fallback**. Try “Why do operating systems use virtual memory?” The backend holds the key and applies a timeout, a one-at-a-time rate limit, and a 320-token output cap. The browser displays the provider's token count when available. The key-enabled server binds to loopback by default. Gemini is disabled for the default demo and benchmark. An external answer appears as **External draft**.

## Source layout

- `dist/engine.mjs` — graph planning, execution, confidence, and stop decisions
- `dist/knowledge.mjs` — fictional handbook and local fact bank
- `dist/media.mjs` — browser media decoding
- `dist/benchmark.mjs` — shared experiment and grading
- `dist/app.mjs` — interactive workbench and trace
- `server.mjs` — local web server and optional Gemini route
- `tests/` — regression tests and shared fixture loading
