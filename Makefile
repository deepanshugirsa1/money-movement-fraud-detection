.PHONY: install demo full test dashboard
install:
	pip install -e ".[dev,dashboard]"
demo:       ## about 420,000 events, under a minute. Leaves the committed results alone
	python -m mmfd.generate --accounts 20000
	python -m mmfd.pipeline --artifacts data/demo_artifacts
full:       ## about 8.4 million events. Rewrites artifacts/
	python -m mmfd.generate --accounts 400000
	python -m mmfd.pipeline
test:
	pytest -q
dashboard:
	streamlit run dashboard/app.py
