# NeuroRoute

NeuroRoute is a browser demo of adaptive AI inference. A simple question can take a short route, while a policy question can search a handbook, ask for a missing detail, or check its answer against a source. The app shows each route as a graph and compares its compute and latency with a fixed pipeline. The built-in demo runs with zero API calls.

## Project Structure

```text
Spectov_hackathon/
├── public/            # Browser interface and inference engine
│   ├── index.html      # Main page
│   ├── style.css       # Interface styles
│   ├── app.mjs         # Playground and execution graph
│   ├── engine.mjs      # Routing, verification, and stop decisions
│   ├── knowledge.mjs   # Sample handbook and quick facts
│   ├── media.mjs       # Image and audio processing
│   ├── benchmark.mjs   # Benchmark cases and scoring
│   └── assets/        # Fonts and sample media
├── tests/             # Inference and benchmark tests
├── benchmark-cli.mjs  # Terminal benchmark
└── server.mjs         # Local server
```

## Links

- [Live demo](https://neuroroutebydeepak.netlify.app/)
- [GitHub repository](https://github.com/Deepak4053/Spectov_hackathon)
- [Download the source ZIP](https://github.com/Deepak4053/Spectov_hackathon/archive/refs/heads/main.zip)

## Clone and Run

Use Node.js 20 or newer.

```bash
git clone https://github.com/Deepak4053/Spectov_hackathon.git
cd Spectov_hackathon
npm start
```

Open [http://localhost:3000](http://localhost:3000) in your browser.
