# AdapterLens

See when a rank-one update changes a sentiment label and when it only moves the margin. Each prompt keeps its frozen prediction alongside the adapted one.

[MiniLM L6 · int8](study.py) · UCI Sentiment · [Command-line guide](guide/cli.md) · [Run locally](#run-locally)

![AdapterLens — Response pairs](guide/screenshots/response-pairs.jpg)

## Follow a label flip

Enter one review per line and compare labels at strength zero. Repeat at strength one with identical text. Use **Layers ↗** on any pair to read the six displacement magnitudes. The two accuracy values come from the IMDb holdout, independently of the prompts you entered.

![AdapterLens — Layer profile](guide/screenshots/layer-profile.jpg)

## From pooled states to decisions

The frozen MiniLM encoder supplies mean-pooled features. A class direction fitted to Amazon reviews receives a rank-one residual fitted on Yelp. Each layer is probed independently. This experiment cannot show causal propagation through the transformer. The separate training screen fits a small local model. The CLI also accepts compatible PEFT checkpoints.

### Included reference run

**Base accuracy** 75.0% · **Adapted** 80.0% · **Holdout** 40

The [reference report](reference.json) opens before the first run. Screenshots show fresh local runs. Measurements can vary between machines.

### Files to keep

Compare per-prompt margins in results.csv. The adapter.npz archive stores the fitted directions and strength. Custom training also exports its response table and learning curve. Use the saved-run menu to reopen a result. Download the files you need before deleting a run or signing out.

## Train adapter

Edit the test prompts. Change rank and steps, run the comparison and check the changed responses, loss trace and layer differences. Download the weights or use the CLI to retest them.

![AdapterLens — Train adapter](guide/screenshots/train-adapter.jpg)

See the [CLI guide](guide/cli.md) for inputs, commands and optional dependencies.

## Run locally

Use Python 3.12 in a fresh environment. The first setup needs internet access for packages and checksum-verified assets.

~~~sh
git clone https://github.com/MudassirAbbass/AdapterLens.git
cd AdapterLens
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-service.txt
python fetch_assets.py
python server.py
~~~

On Windows, run `Setup.cmd` once and then `Start.cmd`. In PowerShell, the activation command is `.\.venv\Scripts\Activate.ps1`.

Open [localhost on port 8922](http://127.0.0.1:8922/). The service binds to loopback by default. Set `PORT` to change the port. In VS Code, open [AdapterLens.code-workspace](AdapterLens.code-workspace) and use **Terminal → Run Task** after setup.

## Verification

Run `python -m unittest -v` for the 11 Python tests. To exercise the interface, keep the local server running on its default port. In a second terminal at the repository root, run the following with Node.js and npm installed.

~~~sh
npm install --no-save --package-lock=false playwright
npx playwright install chromium
node tests/workflow.cjs
~~~

The browser test runs **Response pairs**, opens **Layer profile**, submits the example in **Train adapter**, downloads an artifact and checks saved results and narrow-screen layout. It removes its test runs on success. Set `CAPTURE=1` to refresh the three screenshot files.

## Code and storage

- [frontend/](frontend/) contains the browser interface. [server.py](server.py) serves it with Flask and Waitress, manages sessions and indexes runs in SQLite.
- [study.py](study.py) runs MiniLM L6 · int8 on UCI Sentiment. [fetch_assets.py](fetch_assets.py) defines asset URLs and SHA-256 checks.
- [app.py](app.py) handles inputs for **Train adapter**. [main.py](main.py) is the corresponding CLI. Run `python app.py` for that workflow alone.
- Local assets live in `assets/`. Service files stay under `outputs/service/` unless `DATA_DIR` is set. The browser cookie identifies the session. The service retains up to 50 runs per session and cleans expired runs after seven days. Files are unencrypted. Use non-sensitive data only.

The [Dockerfile](Dockerfile) uses internal port 8080 and `/data`. For private network hosting, configure `WORKSPACE_KEY` with at least 24 random characters, terminate TLS, enable `SECURE_COOKIES=1` and use one process per writable data directory. The shared key is a workspace gate. It does not provide per-user accounts. `PUBLIC_DEMO=1` restricts custom uploads when no key is set.

## Data and model credits

- [Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences), Kotzias et al., CC BY 4.0. First 40 records each from Amazon, Yelp and IMDb.
- [Xenova MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2), quantized all-MiniLM-L6-v2 from sentence-transformers. Attention-masked mean pooling, 128-token limit, unit normalization.
- Model and dataset downloads are pinned by SHA-256. Upstream licences and attribution requirements continue to apply. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
