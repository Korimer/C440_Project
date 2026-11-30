# Secret Hitler Persuasion Annotation Study

CS440 Final Project — Group 15: Nick Howard, Kaden Love, Munisa Yakubova

Can LLM agents label persuasion strategies in game conversations as reliably as humans?
We recorded games of *Secret Hitler* with Aria glasses, transcribed and hand-corrected
the conversations, and had both humans and an LLM agent (qwen2.5:7b via Ollama) label
each utterance with persuasion strategies adapted from Lai et al. (2022).
Agreement is measured with Krippendorff's α and Cohen's κ.

## Persuasion strategies (Codebook v0.1)

| Code | Strategy |
|------|----------|
| ID   | Identity Declaration |
| ACC  | Accusation |
| INT  | Interrogation |
| CFA  | Call for Action |
| DEF  | Defense |
| EVI  | Evidence |
| NONE | No Strategy |

## Repository layout

- `game_transcripts/` — corrected transcripts and human/agent annotation sheets
- `src/` — annotation pipeline (`sh_annotate`), results plots (`results`), and `compare_annotations`
- `Persuasion Annotation Study.pdf` — study design and codebook
- `flake.nix`, `.envrc` — Nix development environment

## Usage

Requires [Ollama](https://ollama.com) with the model pulled (e.g. `qwen2.5:7b`). Run from `src/`.


# Annotate csv
python -m sh_annotate        
usage: python -m sh_annotate [-h] --model MODEL [--prompt PROMPT] [--turns-out TURNS_OUT] [--labels-out LABELS_OUT]
                             [--csv-out CSV_OUT] [--export-root EXPORT_ROOT] [--master-out MASTER_OUT]
                             [--sheet-out SHEET_OUT] [--session SESSION] [--context-turns CONTEXT_TURNS]
                             [--num-ctx NUM_CTX] [--limit LIMIT] [--detail]
                             raw

# Generate results diagram
python -m results        
usage: python -m results [-h] [--rater NAME=CSV] [--agent NAME=CSV] [--labels JSONL] [--out-dir OUT_DIR]
                         [--bootstrap BOOTSTRAP]
                         game
# Compare Annotations
python -m compare_annotations
usage: python -m compare_annotations [-h] [--names NAME_A NAME_B] [--out OUT] file_a file_b

## Results (Game 8, preliminary)

Human–human α ranged from 0.05 (EVI) to 0.57 (ID). See the report for full tables.


[Co-Authored-By: ](https://github.com/Korimer/C440_Project)
