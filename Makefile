# Тонкая обёртка над CLI (основной способ запуска: python -m triage.cli <command>)
PY ?= python
CLI = $(PY) -m triage.cli

.PHONY: setup data eda sample label gold-export gold-import split error-analysis eval-attributes eval-ner train-baseline train-intent train-attributes train-ner build-kb eval-retrieval eval-generation eval-all demo test

setup:
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .
data:             ; $(CLI) data
eda:              ; $(CLI) eda
sample:           ; $(CLI) sample
label:            ; $(CLI) label
gold-export:      ; $(CLI) gold-export
gold-import:      ; $(CLI) gold-import
split:            ; $(CLI) split
train-baseline:   ; $(CLI) train-baseline
train-intent:     ; $(CLI) train-intent
train-attributes: ; $(CLI) train-attributes
train-ner:        ; $(CLI) train-ner
eval-ner:         ; $(CLI) eval-ner
eval-attributes:  ; $(CLI) eval-attributes
error-analysis:   ; $(CLI) error-analysis
build-kb:         ; $(CLI) build-kb
eval-retrieval:   ; $(CLI) eval-retrieval
eval-generation:  ; $(CLI) eval-generation
eval-all:         ; $(CLI) eval-all
demo:             ; $(CLI) demo
test:             ; $(PY) -m pytest
