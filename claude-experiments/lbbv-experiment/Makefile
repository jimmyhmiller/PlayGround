LLVM_BIN ?= $(shell brew --prefix llvm 2>/dev/null)/bin
CLANG = $(LLVM_BIN)/clang
LLVM_CONFIG = $(LLVM_BIN)/llvm-config
LLVM_CPPFLAGS = -I$(shell $(LLVM_CONFIG) --includedir)
LLVM_LDLIBS = $(shell $(LLVM_CONFIG) --ldflags --libs --system-libs --link-shared) -Wl,-rpath,$(shell $(LLVM_CONFIG) --libdir)
CFLAGS = -std=c11 -O2 -Wall -Wextra -Werror

.PHONY: test clean

experiment: experiment.c native.c native.h program.c program.h thread.h semantics.h interpreter.ll jit.ll
	$(CLANG) $(CPPFLAGS) $(LLVM_CPPFLAGS) $(CFLAGS) '-DINTERPRETER_IR="$(CURDIR)/jit.ll"' $(LDFLAGS) -o $@ experiment.c native.c program.c interpreter.ll $(LLVM_LDLIBS) $(LDLIBS)

interpreter.ll: interpreter.c program.h thread.h semantics.h
	$(CLANG) $(CPPFLAGS) $(CFLAGS) -O0 -Xclang -disable-O0-optnone -fPIC -emit-llvm -S $< -o $@

templates.ll: templates.c program.h semantics.h
	$(CLANG) $(CPPFLAGS) $(CFLAGS) -O3 -fPIC -emit-llvm -S $< -o $@

jit.ll: interpreter.ll templates.ll
	$(LLVM_BIN)/llvm-link -S $^ -o $@

test: experiment
	sh test.sh

clean:
	rm -f experiment interpreter.ll templates.ll jit.ll
