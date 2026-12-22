.PHONY: setup dev build test test-rust test-python eval clean

PORT ?= 8090
EMBEDDER ?= fastembed
EVAL_CORPUS ?= /tmp/kestrel_eval_corpus

setup:
	python3 -m pip install -r model_prep/requirements.txt
	cd rust && cargo fetch

dev:
	cd rust && PORT=$(PORT) KESTREL_EMBEDDER=$(EMBEDDER) KESTREL_STATIC_DIR=static cargo run

build:
	cd rust && cargo build --release

test: test-rust test-python

test-rust:
	cd rust && cargo test

test-python:
	python3 -m unittest discover -s model_prep -p "test_*.py" -v

eval:
	python3 model_prep/eval_retrieval.py --base-url http://127.0.0.1:$(PORT) --seed-corpus $(EVAL_CORPUS)

clean:
	rm -rf rust/target data .fastembed_cache model_prep/__pycache__ model_prep/artifacts $(EVAL_CORPUS)
