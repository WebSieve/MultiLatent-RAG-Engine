.PHONY: sync develop build test bench clean fmt

sync:
	uv sync --extra dev

develop:
	PYO3_PYTHON=$$(pwd)/.venv/bin/python $$(pwd)/.venv/bin/maturin build --manifest-path crates/multilatent_core/Cargo.toml --out target/wheels
	$$(pwd)/.venv/bin/python -c "import glob,os,zipfile; w=sorted(glob.glob('target/wheels/multilatent_rag_engine-*.whl'))[-1]; d='src/multilatent_rag_engine'; [os.remove(os.path.join(d,f)) for f in os.listdir(d) if f.startswith('_core') and f.endswith('.so')]; z=zipfile.ZipFile(w); n=[x for x in z.namelist() if x.endswith('.so') and '/_core' in x][0]; open(os.path.join(d,os.path.basename(n)),'wb').write(z.read(n)); print('installed', os.path.basename(n), 'from', w)"
	$$(pwd)/.venv/bin/python -c "import multilatent_rag_engine._core; print('core ok')"

build:
	PYO3_PYTHON=$$(pwd)/.venv/bin/python $$(pwd)/.venv/bin/maturin build --release --manifest-path crates/multilatent_core/Cargo.toml

test:
	$$(pwd)/.venv/bin/python -m pytest -q

bench:
	$$(pwd)/.venv/bin/python scripts/verify_memory.py

clean:
	rm -rf target dist build .pytest_cache
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

fmt:
	cargo fmt --all
