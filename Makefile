.PHONY: install data test stage1 notebooks
install:
	pip install -e ".[explain,dev,notebooks]"
data:
	bash scripts/get_public_dataset.sh
test:
	pytest -q
stage1:            ## reproduce every Stage I result (STRIDE=1 for full resolution, slow)
	bash scripts/run_stage1.sh
notebooks:
	python scripts/build_notebooks.py
	jupyter nbconvert --to notebook --execute --inplace Co2_Notebook.ipynb Fuel_Notebook.ipynb
