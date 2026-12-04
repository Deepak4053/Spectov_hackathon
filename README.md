# NeuroRoute

NeuroRoute is a browser demo of adaptive AI inference. A simple question can take a short route, while a policy question can search a handbook, ask for a missing detail, or check its answer against a source. The app shows each route as a graph and compares its compute and latency with a fixed pipeline. The inference engine is written in Python and runs in the browser using the bundled [Pyodide](https://pyodide.org/) runtime. The built-in demo uses zero inference API calls.

## Project Structure

```text
Spectov_hackathon/
├── public/                  # Browser interface and inference engine
│   ├── index.html           # Main page
│   ├── style.css            # Interface styles
│   ├── app.mjs              # Browser controls and execution graph
│   ├── neuroroute.py        # Routing, verification, and benchmark
│   ├── inference-data.json  # Handbook, examples, and test cases
│   ├── python-worker.mjs    # Runs Python in a browser worker
│   ├── vendor/pyodide/      # Bundled Python runtime
│   └── assets/              # Fonts and sample media
├── tests/                   # Inference and benchmark tests
├── benchmark_cli.py         # Terminal benchmark
└── server.py                # Local server
```

## Links

- [Live demo](https://neuroroutebydeepak.netlify.app/)
- [GitHub repository](https://github.com/Deepak4053/Spectov_hackathon)
- [Download the source ZIP](https://github.com/Deepak4053/Spectov_hackathon/archive/refs/heads/main.zip)

## Clone and Run

Use Python 3.10 or newer.

```bash
git clone https://github.com/Deepak4053/Spectov_hackathon.git
cd Spectov_hackathon
python server.py
```

Open [http://localhost:3000](http://localhost:3000) in your browser.
