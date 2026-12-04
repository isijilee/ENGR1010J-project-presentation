# TinyGPT · Group 5 presentation

Scroll-based presentation for the TinyGPT project (a one-block causal Transformer written in C).

**Open:** double-click `index.html`, or visit the GitHub Pages site.

## Presenting

| Key | Action |
|---|---|
| ↓ → Space PageDown | next section |
| ↑ ← PageUp | previous section |
| T | show / hide the 4-minute timer |

Sections: TinyGPT → The question → Pipeline → Words → numbers → Attention → vs Bigram → Try it → Limits → Bonus → Thanks.

To show presenter names on each section, fill in `SPEAKERS` near the top of the script in `index.html`.

## Where the numbers come from

- `weights.js`: the trained weights from `proj/include/weights.h`, unchanged.
- `model.js`: our C forward pass (tokenize, embeddings, attention, feed-forward, softmax) ported line by line to JavaScript, so the page can run the model live.
- Its outputs match our C program to 3 decimals (cave 99.999%, the same attention matrix). The graded demo is still the C program.

Built with help from an AI assistant (Claude); the team reviewed it and checked every number against the C program.
