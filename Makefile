run:
	uv run photo-restore assets/demo/damaged.png --overwrite

test:
	uv run pytest

eval:
	uv run python evals/run.py

demo:
	uv run python evals/make_demo.py

.PHONY: run test eval demo
