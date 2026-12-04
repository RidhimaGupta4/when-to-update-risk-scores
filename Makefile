.PHONY: install test dev final analyse figures realdata-dev realdata-final stan-check dashboard all clean-dev

PY ?= python3

install:
	$(PY) -m pip install -r requirements.txt

test:            ## leakage + correctness + Part B pipeline tests
	$(PY) -m pytest -q

dev:             ## development run (development seeds only, 2 reps per scenario)
	$(PY) scripts/run_simulation.py --mode dev --part core --reps 2 --jobs 2

final:           ## the pre-registered final runs (refuses to run if the protocol changed)
	bash scripts/run_all_final.sh

analyse:
	$(PY) scripts/analyse_simulation.py

figures:
	$(PY) scripts/make_figures.py

realdata-dev:    ## Part B, development hospital only (set A)
	$(PY) scripts/run_realdata.py --dev-dir data/training_setA --dev-tag A

realdata-final:  ## Part B, the single locked external evaluation (A -> B), then reverse (B -> A)
	$(PY) scripts/run_realdata.py --dev-dir data/training_setA --dev-tag A --ext-dir data/training_setB --ext-tag B --final
	$(PY) scripts/run_realdata.py --dev-dir data/training_setB --dev-tag B --ext-dir data/training_setA --ext-tag A --final
	$(PY) scripts/make_realdata_figures.py

stan-check:      ## refit the joint model in Stan on the same seeds and compare with NumPyro
	$(PY) scripts/run_stan_crosscheck.py
	$(PY) scripts/compare_stan_numpyro.py

dashboard:       ## interactive dashboard -> docs/index.html, graphical abstract
	$(PY) scripts/build_dashboard.py
	cd scripts && $(PY) make_graphical_abstract.py

all: test final analyse figures dashboard

clean-dev:
	rm -rf results/sim/dev
