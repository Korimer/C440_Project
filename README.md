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


Co-Authored-By: 
