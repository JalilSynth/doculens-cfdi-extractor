.PHONY: data cache train eval test serve

data:
	python scripts/build_dataset.py

cache:
	python scripts/cache_text.py --split train
	python scripts/cache_text.py --split eval --variants none deskew deskew+denoise deskew+denoise+flatten default default+otsu default+adaptive default+upscale

train:
	python scripts/train_ner.py

eval:
	python scripts/evaluate.py --latency

test:
	pytest -q

serve:
	uvicorn doculens.api:app --reload
