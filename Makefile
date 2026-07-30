.PHONY: verify reproduce compile-check

verify:
	python verify_release.py

compile-check:
	python -m compileall -q scripts verify_release.py

reproduce:
	./run_all.sh
