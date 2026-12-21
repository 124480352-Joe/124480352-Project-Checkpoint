CheckPoint: how to install, run and test
========================================

CheckPoint helps a person fact-check a spoken debate as it happens. It turns
the speech into text, picks out claims, checks them against the sources you
choose, and shows a card for each claim with a verdict and the evidence
behind it. A person approves, edits or rejects every card.

By default it runs offline with simple stand-ins and example data (a city and
two candidates, A and B). Real speech recognition (Whisper) and a real
language model (a small open-source model running on your own computer) can be
switched on one at a time. Both are free and need no account or key.


___________________________________________________________________________

INSTALL

You need Python 3.10 or newer. Open a terminal in this folder, then run these
three commands one at a time. On Windows:

    python -m venv .venv

    .venv\Scripts\activate

    pip install -r requirements.txt

On Mac or Linux, use "source .venv/bin/activate" in place of the second
command.


___________________________________________________________________________

RUN

Start the application with this command:

    python -m checkpoint

Then open http://127.0.0.1:5000 in your browser. Leave all the sources ticked
and press Start debate. Cards appear over about a minute. Open a card, read
the evidence, then approve, edit or reject it.

To see the source choice working, run the debate again with the council
budget documents unticked. The transport budget claim changes from Supported
to Not enough evidence.


___________________________________________________________________________

TEST

Run this command. All the tests should pass within about a minute:

    pytest

The tests that need the numpy library are skipped if it is not installed.
They run once you have done the real speech step below.


___________________________________________________________________________

REAL SPEECH RECOGNITION (OPTIONAL)

This uses Whisper, an open-source speech model that runs on your computer.
The first run downloads the model (about 150 MB for the default size).

    pip install -r requirements-real.txt

    python -m tools.make_example_audio

The second command makes a spoken version of the example debate with your
computer's own voices and saves it to data/example/example_debate.wav. Then
copy .env.example to .env, and set these two lines in it:

    CHECKPOINT_TRANSCRIBER=whisper

    CHECKPOINT_AUDIO=data/example/example_debate.wav

Run python -m checkpoint again. The transcript now comes from the audio, not
from the script. To measure how well it hears the recording, run:

    python -m tools.transcribe_check

It prints the word error rate and how many of the figures were heard
correctly, and saves the table to the results folder. Your own recording must
be 16 kHz, mono, 16-bit WAV. The app tells you if it is not, and prints the
ffmpeg command that converts it.


___________________________________________________________________________

LIVE MICROPHONE (OPTIONAL)

This lets you speak into a headset and see claims checked as you talk. It
needs the real speech recognition above, and the sounddevice library, which
requirements-real.txt installs. First find your headset:

    python -m tools.list_microphones

It prints a number for each microphone. In .env set:

    CHECKPOINT_TRANSCRIBER=whisper

    CHECKPOINT_AUDIO=mic

    CHECKPOINT_MIC_DEVICE=3

Use the number from the list, or leave that line blank for the computer's
default microphone. Run python -m checkpoint, press Start debate, and speak
clearly in full sentences. A level bar on the live page shows that the
microphone is hearing you. Press Stop debate when you have finished, or it
stops by itself after CHECKPOINT_MAX_MINUTES.

Expect a delay of roughly 10 to 20 seconds between speaking and a card
appearing: the speech is collected in short pieces, turned into text, then
the claim is checked. A computer without a graphics card will be slower with
the larger Whisper sizes, so keep WHISPER_MODEL=base or tiny for live use.
If Windows asks whether the program may use the microphone, allow it. If the
page says the microphone could not be opened, it tells you what to check.


___________________________________________________________________________

REAL LANGUAGE MODEL (OPTIONAL)

This uses Ollama (https://ollama.com), which runs open-source models on your
computer. Install Ollama, then download a small model, for example:

    ollama pull llama3.2:3b

In .env set:

    CHECKPOINT_LLM=local

    LLM_MODEL=llama3.2:3b

Run python -m checkpoint again. The claim detector and the verifier now use
the model. Its answers still pass the same checks as before, so a bad answer
becomes "Not enough evidence" and never a wrong verdict. The live page shows
how many model calls have been used, against the limit in LLM_CALL_BUDGET.

To use an online service instead, set CHECKPOINT_LLM=http and put the address
and key in .env (LLM_BASE_URL and LLM_API_KEY). The .env file is not
committed to git. Never paste a key anywhere else.


___________________________________________________________________________

MEASURE THE AI

This runs the claim detector and the verifier on a set of 30 labelled claims
and 16 labelled sentences, and saves a results table to the results folder:

    python -m tools.evaluate

Run it once with the default stand-ins and once with the real model switched
on (see above) and keep both files. The stand-ins were written for the
example debate, so only the real model's numbers measure the AI.


___________________________________________________________________________

FAILURE DEMO

To show that the app copes when a part breaks, set CHECKPOINT_DEMO_CONTROLS=1
in .env. A "Failure demo" box then appears on the live page, with a button for
each part: speech recognition, claim detection, the checking service, and the
sources (which stall past their time limit). The page shows a plain message,
the affected cards say "Check unavailable", and the transcript keeps running.
Press the button again to bring the part back.


___________________________________________________________________________

The application code is in the checkpoint folder, with one module for each
component. The example sources, debate script and labelled claims are in the
data/example folder, the evaluation tools are in the tools folder, and the
automated tests are in the tests folder.
