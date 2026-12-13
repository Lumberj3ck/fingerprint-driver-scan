# Standalone builds of the driver's matcher (driver/elan0903/e0903-match.c), outside libfprint.
#   e0903test    : score touch directories against an exported template (see e0903test.c)
#   libe0903.so  : the matcher for Python via ctypes (analysis/eval_both.py, validate_port.py)
D       := ../driver/elan0903
CFLAGS  ?= -O2
CFLAGS  += -Wall -Wextra -std=c11 -D_DEFAULT_SOURCE -I$(D)

all: e0903test libe0903.so

e0903test: e0903test.c $(D)/e0903-match.c $(D)/e0903-match.h
	$(CC) $(CFLAGS) -o $@ e0903test.c $(D)/e0903-match.c -lm

libe0903.so: e0903lib.c $(D)/e0903-match.c $(D)/e0903-match.h
	$(CC) $(CFLAGS) -shared -fPIC -o $@ e0903lib.c $(D)/e0903-match.c -lm

clean:
	rm -f e0903test libe0903.so

.PHONY: all clean
