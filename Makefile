.PHONY: install verify data train eval clean

install:
	pip install -e ".[dev]"

verify:
	python scripts/verify_setup.py

data:
	python scripts/build_dataset.py

train:
	python scripts/train_omni_dna.py

eval:
	python scripts/run_experiment.py --config configs/experiment/b6_threshold_routing.yaml

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +