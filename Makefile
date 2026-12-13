CC = gcc
CFLAGS = -Wall -Wextra -O2
LDFLAGS = -pthread -lm

all: smartqueue

smartqueue: src/smartqueue.c src/common.h
	$(CC) $(CFLAGS) src/smartqueue.c -o smartqueue $(LDFLAGS)

train:
	python3 python/generate_and_train.py

eval: smartqueue
	python3 python/evaluate_and_plot.py

run-all: train eval

clean:
	rm -f smartqueue data/*.csv data/model_params.txt results/*.png results/*.csv
