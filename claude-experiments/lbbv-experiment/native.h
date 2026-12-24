#ifndef NATIVE_H
#define NATIVE_H

#include "thread.h"
#include <llvm-c/LLJIT.h>

typedef struct {
    LLVMOrcLLJITRef engine;
    LLVMMemoryBufferRef interpreter;
} NativeCompiler;

int native_init(NativeCompiler *compiler);
int native_dispose(NativeCompiler *compiler);
NativeBlock native_compile(NativeCompiler *compiler, Version *version, const Block *block,
                           unsigned serial, unsigned pc, unsigned known, unsigned landing, int dump_ir, int whole_block);

#endif
