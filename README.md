# AdapterLens

## Open this project

This folder runs independently. Extract it completely. On Windows double-click Start.cmd. If Python packages are missing, use Setup.cmd to create a local virtual environment and install the base dependencies, then reopen Start.cmd. Python 3.11 or 3.12 is recommended. Where the installed Codex runtime is available, the launcher can use it directly. No other project directory is needed.

On any supported desktop, run these commands in this directory using the same Python environment.

~~~sh
python -m pip install -r requirements.txt
python app.py
~~~

The app opens in your browser on a loopback address. If it does not open, use the URL printed in the terminal. Keep the terminal open while working and press Ctrl+C to exit.

## Workflow

Edit the test prompts. Change rank and steps, run the comparison and check the changed responses, loss trace and layer differences. Download the weights or use the CLI to retest them.

The initial page displays a saved example. Use **Compare responses** for a new result. The browser saves each run under outputs/runs with separate input and result files. Previous runs reopens reports and does not restore input fields. The command line defaults to outputs. Only use trusted files. Uploads and results remain locally in plain text or their original format, including any partially completed run. For upload-enabled projects keep the batch below 32 MB.

## Verification

Run python -m unittest -v to exercise core functions, the local server, an end-to-end run and downloads. Tests use temporary folders. The base path is tested on Windows with Python 3.12. The supplied examples are for checking the workflow. They do not establish accuracy on a real dataset.

### Additional packages

The default mode works without the heavy ML stack. Optional engines require a compatible installation from optional.txt. Their numerical results have not been verified on the build computer. Use the same Python environment for the installation and app. On Windows after Setup.cmd use .venv\Scripts\python.exe -m pip install -r optional.txt.

## Command line

Compare greedy responses, next-token Jensen-Shannon divergence and hidden state RMS changes. Inspect responses.csv.

## Quick start

Run in this directory with Python 3.11 or 3.12. A virtual environment is recommended.

~~~sh
python -m pip install -r requirements.txt
python main.py
python -m unittest -v
~~~

The default run uses local examples. Results go in `outputs/`. Repeating a command can replace its reports. Use `--out DIRECTORY` to keep runs separate.

Install the additional backend dependencies in a separate environment with `python -m pip install -r optional.txt`.

## Experiment

~~~sh
python main.py --base /path/to/base --adapter /path/to/peft-lora --prompts prompts.json --out outputs/hf
~~~

Use compatible Hugging Face causal LM and PEFT LoRA checkpoints with the same vocabulary, no merged weights or modified base biases. CPU float32 needs adequate memory. A model ID may download weights. The adapter is disabled for the baseline. Hidden states are measured on the same input (first 256 tokens subject to tokenizer truncation settings), excluding embeddings. Block numbering starts at 1. Generation is greedy up to 32 new tokens. Only the test array is needed for this mode.

The local demo fits a least-squares base head then learns rank-3 nonlinear residual adapters with gradient descent across three single-head causal attention blocks. It predicts a single class per prompt. It illustrates the method on invented support tickets, including a repeated training prompt as a control. It is not a pretrained language model or a generalization study. Edit the training triples (prompt, base label, desired label) and test prompts in prompts.json. Keep prompts within 128 words. Words outside the training vocabulary share a zero embedding. Activation differences alone cannot establish causality.


## Save, retest and train

~~~sh
python main.py --rank 4 --steps 150 --out outputs/first
python main.py --checkpoint outputs/first/adapter.npz --prompts prompts.json --out outputs/retest
~~~

The NPZ contains all local weights, labels, training vocabulary and loss history. Retesting uses only the test prompts. The learning curve records loss before each gradient update. With optional dependencies installed, python train.py trains a small GPT-2 architecture from scratch using the supplied triples, trains a PEFT LoRA adapter and runs the comparison. The resulting weights are under outputs/backends. This optional run uses local data and needs no downloaded model checkpoint. For external checkpoints use main.py as described above.
