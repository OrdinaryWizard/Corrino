.DEFAULT_GOAL = run

run:
	mkdir -p ./out
	gcc -O3 -fPIC -shared -o out/libcorrino.so src/corrino.c -lm
	python3 python/backtests.py

build_lib:
	mkdir -p ./out
	gcc -O3 -fPIC -shared -o out/libcorrino.so src/corrino.c -lm
