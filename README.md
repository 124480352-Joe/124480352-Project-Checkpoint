# Checkpoint – Deliverable 2 (technical checkpoint)

Checkpoint helps a human reviewer fact-check a spoken debate as it happens. Before the debate the
reviewer says what it is about and which websites may be used as evidence. During the debate,
Checkpoint turns the audio into a transcript, picks out checkable claims, looks them up in the
chosen sources only, and shows a card with a verdict (Supported / Contradicted / Not enough
evidence), the evidence used and the sources checked. A person approves, edits or rejects each card.

This is a **prototype**. It follows the logical architecture from Deliverable 1 (one module per
component, talking only through the interfaces in `checkpoint/contracts.py`). The parts that need
a real speech model or language model are replaced by simple stand-ins behind the same interfaces,
and all evidence is **plain example data about an unnamed city, with two candidates, A and B**. See the technical
document for what is built, simplified, mocked or deferred.

## Install

Needs Python 3.10 or newer (tested here on 3.13).

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```
python -m checkpoint
```

Open http://127.0.0.1:5000 , fill in the brief, tick the sources you want and press **Start debate**.
The example debate plays in real time (about a minute) and cards appear as it goes. Open a card, read the evidence, then approve, edit or
reject it. Try the debate twice, once with every source ticked and once with the council documents
unticked, and compare line 10 ("The transport budget is 31 million").

By default no language model is used (`CHECKPOINT_MODE=doubles`), so no account or key is needed
and nothing leaves your computer.

## Test

```
pytest
```

One command runs every test (about 4 seconds). The tests cover each component on its own, the whole
chain with the example debate, the web routes, the architecture rules (components only use the
interfaces) and a check that no access key is in the code.

## Optional: use a real language model

Not needed for the tests or the demo. Copy `.env.example` to `.env`, fill in the values and set
`CHECKPOINT_MODE=real`. `.env` is ignored by git, and the key is only read from the environment.
This path (and the optional speech model in `checkpoint/transcriber.py`) is written but has not been
run against a live service; the tests exercise it with a fake model.

## Layout

```
checkpoint/            one module per component (see contracts.py for the interfaces)
  adapters/            one adapter per evidence source
  standins/            simple replacements for the speech and language models
  review_ui/           pages and style for the browser front end
data/example/        example evidence, source list, brief and debate script
tests/                 unit, scenario, web and architecture tests
```
