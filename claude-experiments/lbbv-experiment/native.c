#include "native.h"

#include <llvm-c/Core.h>
#include <llvm-c/IRReader.h>
#include <llvm-c/Target.h>
#include <llvm-c/Transforms/PassBuilder.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int report(LLVMErrorRef error)
{
    if (!error)
        return 1;
    char *message = LLVMGetErrorMessage(error);
    fprintf(stderr, "LLVM: %s\n", message);
    LLVMDisposeErrorMessage(message);
    return 0;
}

int native_init(NativeCompiler *compiler)
{
    if (LLVMInitializeNativeTarget() || LLVMInitializeNativeAsmPrinter() ||
        LLVMInitializeNativeAsmParser()) {
        fputs("Could not initialize the native LLVM target\n", stderr);
        return 0;
    }
    char *message = NULL;
    if (LLVMCreateMemoryBufferWithContentsOfFile(INTERPRETER_IR,
                                                 &compiler->interpreter, &message)) {
        fprintf(stderr, "%s\n", message);
        LLVMDisposeMessage(message);
        return 0;
    }
    if (!report(LLVMOrcCreateLLJIT(&compiler->engine, NULL))) {
        LLVMDisposeMemoryBuffer(compiler->interpreter);
        return 0;
    }
    return 1;
}

int native_dispose(NativeCompiler *compiler)
{
    LLVMDisposeMemoryBuffer(compiler->interpreter);
    return report(LLVMOrcDisposeLLJIT(compiler->engine));
}

static LLVMModuleRef native_module(NativeCompiler *compiler, LLVMContextRef context)
{
    LLVMModuleRef module;
    char *message = NULL;
    if (LLVMParseIRInContext2(context, compiler->interpreter, &module, &message)) {
        fprintf(stderr, "%s\n", message);
        LLVMDisposeMessage(message);
        return NULL;
    }
    LLVMSetDataLayout(module, LLVMOrcLLJITGetDataLayoutStr(compiler->engine));
    for (LLVMValueRef f = LLVMGetFirstFunction(module); f; f = LLVMGetNextFunction(f))
        if (!LLVMIsDeclaration(f))
            LLVMSetLinkage(f, LLVMInternalLinkage);
    return module;
}

static LLVMValueRef native_words(LLVMModuleRef module, const Block *block)
{
    LLVMTypeRef i32 = LLVMInt32TypeInContext(LLVMGetModuleContext(module));
    unsigned length = HEADER_WORDS + block->words[COUNT] * INSTRUCTION_WORDS;
    LLVMValueRef words[HEADER_WORDS + MAX_INSTRUCTIONS * INSTRUCTION_WORDS];
    for (unsigned i = 0; i < length; ++i)
        words[i] = LLVMConstInt(i32, block->words[i], 0);
    LLVMValueRef guest = LLVMAddGlobal(module, LLVMArrayType2(i32, length), "guest");
    LLVMSetInitializer(guest, LLVMConstArray2(i32, words, length));
    LLVMSetGlobalConstant(guest, 1);
    LLVMSetLinkage(guest, LLVMPrivateLinkage);
    LLVMSetAlignment(guest, _Alignof(uint32_t));
    return guest;
}

static LLVMOrcExecutorAddress native_publish(NativeCompiler *compiler, LLVMModuleRef module,
                                     const char *symbol, const char *label, int dump_ir)
{
    LLVMContextRef context = LLVMGetModuleContext(module);
    LLVMPassBuilderOptionsRef options = LLVMCreatePassBuilderOptions();
    LLVMErrorRef error = LLVMRunPasses(module, "globaldce,always-inline,default<O3>", NULL, options);
    LLVMDisposePassBuilderOptions(options);
    if (!report(error)) {
        LLVMDisposeModule(module);
        LLVMContextDispose(context);
        return 0;
    }
    if (dump_ir) {
        char *ir = LLVMPrintModuleToString(module);
        printf("\nLLVM IR for %s\n%s", label, ir);
        LLVMDisposeMessage(ir);
    }

    LLVMOrcThreadSafeContextRef thread = LLVMOrcCreateNewThreadSafeContextFromLLVMContext(context);
    LLVMOrcThreadSafeModuleRef owned = LLVMOrcCreateNewThreadSafeModule(module, thread);
    LLVMOrcDisposeThreadSafeContext(thread);
    if (!report(LLVMOrcLLJITAddLLVMIRModule(compiler->engine,
                    LLVMOrcLLJITGetMainJITDylib(compiler->engine), owned)))
        return 0;
    LLVMOrcExecutorAddress address;
    if (!report(LLVMOrcLLJITLookup(compiler->engine, &address, symbol)))
        return 0;
    return address;
}


/* Give a conditional block a distinct indirect jump instruction per edge.
 * A single shared jump makes both successors compete for one predictor slot. */
static void build_jump(LLVMBuilderRef builder, LLVMTypeRef signature,
                       LLVMValueRef target, LLVMValueRef args[], LLVMContextRef context,
                       const char *marker)
{
    if (marker) {
        LLVMTypeRef marker_type = LLVMFunctionType(LLVMVoidTypeInContext(context), NULL, 0, 0);
        LLVMValueRef assembly = LLVMGetInlineAsm(marker_type, marker, strlen(marker),
                                                  "", 0, 1, 0, LLVMInlineAsmDialectATT, 0);
        LLVMBuildCall2(builder, marker_type, assembly, NULL, 0, "");
    }
    LLVMValueRef tail = LLVMBuildCall2(builder, signature, target, args, 6, "");
    if (marker) {
        unsigned kind = LLVMGetEnumAttributeKindForName("nomerge", 7);
        LLVMAddCallSiteAttribute(tail, LLVMAttributeFunctionIndex,
                                 LLVMCreateEnumAttribute(context, kind, 0));
    }
    LLVMSetTailCallKind(tail, LLVMTailCallKindMustTail);
    LLVMBuildRetVoid(builder);
}

static void copy_target(LLVMValueRef step, LLVMValueRef entry)
{
    /* The wrapper and C helper must agree on the target to inline. */
    const char *keys[] = {"target-cpu", "target-features", "tune-cpu"};
    for (unsigned i = 0; i < sizeof keys / sizeof *keys; ++i) {
        LLVMAttributeRef attr = LLVMGetStringAttributeAtIndex(
            step, LLVMAttributeFunctionIndex, keys[i], (unsigned)strlen(keys[i]));
        if (attr)
            LLVMAddAttributeAtIndex(entry, LLVMAttributeFunctionIndex, attr);
    }
}

static LLVMValueRef build_body(LLVMModuleRef module, LLVMValueRef step, const Block *block,
                               LLVMValueRef guest, unsigned known, int dump_ir, int whole_block)
{
    LLVMContextRef context = LLVMGetModuleContext(module);
    LLVMTypeRef i32 = LLVMInt32TypeInContext(context);
    LLVMTypeRef pointer = LLVMPointerTypeInContext(context, 0);
    LLVMTypeRef params[] = {pointer, pointer, pointer};
    LLVMTypeRef type = LLVMFunctionType(i32, params, 3, 0);
    LLVMValueRef body = LLVMAddFunction(module, "stitch_block", type);
    LLVMSetLinkage(body, LLVMInternalLinkage);
    copy_target(step, body);
    unsigned attr = LLVMGetEnumAttributeKindForName("alwaysinline", 12);
    LLVMAddAttributeAtIndex(body, LLVMAttributeFunctionIndex,
                            LLVMCreateEnumAttribute(context, attr, 0));

    LLVMBuilderRef builder = LLVMCreateBuilderInContext(context);
    LLVMPositionBuilderAtEnd(builder, LLVMAppendBasicBlockInContext(context, body, "entry"));
    LLVMValueRef state = LLVMGetParam(body, 0);
    LLVMValueRef regs = LLVMGetParam(body, 1);
    LLVMValueRef returned = LLVMGetParam(body, 2);
    if (whole_block) {
        LLVMValueRef execute = LLVMGetNamedFunction(module, "execute_block");
        if (!execute) {
            fputs("Interpreter IR is missing execute_block\n", stderr);
            LLVMDisposeBuilder(builder);
            return NULL;
        }
        LLVMValueRef args[] = {state, regs, returned, guest, LLVMConstInt(i32, known, 0)};
        LLVMValueRef result = LLVMBuildCall2(builder, LLVMGlobalGetValueType(execute),
                                            execute, args, 5, "exit");
        LLVMBuildRet(builder, result);
        LLVMDisposeBuilder(builder);
        return body;
    }
    const uint32_t *words = block->words;
    for (unsigned i = 0; i < words[COUNT]; ++i) {
        const uint32_t *op = words + HEADER_WORDS + i * INSTRUCTION_WORDS;
        InstructionFacts facts = instruction_facts(op, known);
        char name[32];
        if (op[OPCODE] == LITERAL)
            snprintf(name, sizeof name, "template_literal");
        else
            snprintf(name, sizeof name, "template_add_%u_%u", facts.lhs, facts.rhs);
        LLVMValueRef operation = LLVMGetNamedFunction(module, name);
        if (!operation && op[OPCODE] == ADD) {
            snprintf(name, sizeof name, "template_add_0_0");
            operation = LLVMGetNamedFunction(module, name);
        }
        if (!operation) {
            fprintf(stderr, "Missing opcode template %s\n", name);
            LLVMDisposeBuilder(builder);
            return NULL;
        }
        if (dump_ir)
            printf("use %s\n", name);
        LLVMValueRef args[] = {
            state, regs, LLVMConstInt(i32, op[DST], 0), LLVMConstInt(i32, op[LHS], 0),
            LLVMConstInt(i32, op[RHS], 0), LLVMConstInt(i32, op[IMMEDIATE], 0),
        };
        LLVMBuildCall2(builder, LLVMGlobalGetValueType(operation), operation, args, 6, "");
        known = set_fact(known, op[DST], facts.result);
    }

    static const char *const exits[] = {
        [JUMP] = "jump", [IS_FIX] = "is_fix", [IS_REAL] = "is_real", [NONZERO] = "nonzero",
        [FINISH] = "finish", [CALL] = "call", [LESS_LITERAL] = "less_literal",
    };
    unsigned opcode = words[EXIT], reg = words[CONDITION];
    Fact condition = fact_at(known, reg);
    if (opcode == FINISH || opcode == JUMP || opcode == CALL)
        condition = FACT_UNKNOWN;
    char name[32];
    snprintf(name, sizeof name, "template_%s_%u", exits[opcode], condition);
    LLVMValueRef operation = LLVMGetNamedFunction(module, name);
    if (!operation && condition != FACT_UNKNOWN) {
        snprintf(name, sizeof name, "template_%s_0", exits[opcode]);
        operation = LLVMGetNamedFunction(module, name);
    }
    LLVMValueRef facts = LLVMGetNamedFunction(module, "execute_exit");
    if (!operation || !facts) {
        fprintf(stderr, "Missing exit template or fact helper for %s\n", name);
        LLVMDisposeBuilder(builder);
        return NULL;
    }
    if (dump_ir)
        printf("use %s\n", name);
    LLVMValueRef args[] = {regs, returned, LLVMConstInt(i32, reg, 0),
                           LLVMConstInt(i32, words[EXIT_OPERAND], 0)};
    LLVMValueRef edge = LLVMBuildCall2(builder, LLVMGlobalGetValueType(operation),
                                      operation, args, 4, "edge");
    LLVMValueRef fact_args[] = {LLVMConstInt(i32, opcode, 0), LLVMConstInt(i32, reg, 0),
                                edge, LLVMConstInt(i32, known, 0)};
    LLVMValueRef result = LLVMBuildCall2(builder, LLVMGlobalGetValueType(facts),
                                        facts, fact_args, 4, "exit");
    LLVMBuildRet(builder, result);
    LLVMDisposeBuilder(builder);
    return body;
}

NativeBlock native_compile(NativeCompiler *compiler, Version *version, const Block *block,
                           unsigned serial, unsigned pc, unsigned known, unsigned landing, int dump_ir, int whole_block)
{
    LLVMContextRef context = LLVMContextCreate();
    LLVMModuleRef module = native_module(compiler, context);
    if (!module) {
        LLVMContextDispose(context);
        return NULL;
    }
    LLVMValueRef step = LLVMGetNamedFunction(module, "thread_step");
    if (!step) {
        fputs("Interpreter IR is missing native block helpers\n", stderr);
        LLVMDisposeModule(module);
        LLVMContextDispose(context);
        return NULL;
    }
    LLVMTypeRef i32 = LLVMInt32TypeInContext(context);
    LLVMTypeRef i64 = LLVMInt64TypeInContext(context);
    LLVMValueRef guest = native_words(module, block);
    char symbol[32];
    snprintf(symbol, sizeof symbol, "block_%u", serial);
    LLVMTypeRef pointer = LLVMPointerTypeInContext(context, 0);
    LLVMValueRef body = build_body(module, step, block, guest, known, dump_ir, whole_block);
    if (!body) {
        LLVMDisposeModule(module);
        LLVMContextDispose(context);
        return NULL;
    }
    LLVMTypeRef params[] = {pointer, pointer, pointer, i32, i32, i64};
    LLVMTypeRef signature = LLVMFunctionType(LLVMVoidTypeInContext(context), params, 6, 0);
    LLVMValueRef entry = LLVMAddFunction(module, symbol, signature);
    copy_target(step, entry);
    LLVMBuilderRef builder = LLVMCreateBuilderInContext(context);
    LLVMBasicBlockRef start = LLVMAppendBasicBlockInContext(context, entry, "entry");
    LLVMBasicBlockRef chain = LLVMAppendBasicBlockInContext(context, entry, "chain");
    LLVMBasicBlockRef stop = LLVMAppendBasicBlockInContext(context, entry, "stop");
    LLVMPositionBuilderAtEnd(builder, start);
    LLVMValueRef state = LLVMGetParam(entry, 0);
    LLVMValueRef stack = LLVMGetParam(entry, 1);
    LLVMValueRef frame = LLVMBuildAlloca(builder, pointer, "frame");
    LLVMValueRef depth = LLVMBuildAlloca(builder, i32, "depth");
    LLVMValueRef remaining = LLVMBuildAlloca(builder, i32, "remaining");
    LLVMValueRef edge = LLVMBuildAlloca(builder, i32, "edge");
    LLVMValueRef incoming = LLVMBuildAlloca(builder, i64, "incoming");
    LLVMBuildStore(builder, LLVMGetParam(entry, 2), frame);
    LLVMBuildStore(builder, LLVMGetParam(entry, 3), depth);
    LLVMBuildStore(builder, LLVMGetParam(entry, 4), remaining);
    LLVMBuildStore(builder, LLVMGetParam(entry, 5), incoming);
    LLVMValueRef owner = LLVMConstIntToPtr(
        LLVMConstInt(i64, (uintptr_t)version, 0), pointer);
    LLVMValueRef args[] = {state, stack, owner, frame, depth,
                           remaining, incoming, edge, guest,
                           LLVMConstInt(i32, landing, 0), body};
    LLVMValueRef next = LLVMBuildCall2(builder, LLVMGlobalGetValueType(step),
                                      step, args, 11, "next");
    LLVMValueRef linked = LLVMBuildIsNotNull(builder, next, "linked");
    LLVMBuildCondBr(builder, linked, chain, stop);

    LLVMPositionBuilderAtEnd(builder, chain);
    LLVMValueRef successor_args[] = {
        state, stack,
        LLVMBuildLoad2(builder, pointer, frame, "next_frame"),
        LLVMBuildLoad2(builder, i32, depth, "next_depth"),
        LLVMBuildLoad2(builder, i32, remaining, "next_remaining"),
        LLVMBuildLoad2(builder, i64, incoming, "next_value"),
    };
#if defined(__aarch64__)
    if ((block->words[EXIT] == NONZERO || block->words[EXIT] == IS_FIX ||
         block->words[EXIT] == LESS_LITERAL || block->words[EXIT] == IS_REAL) &&
        block->words[TARGET_FALSE] != block->words[TARGET_TRUE]) {
        LLVMBasicBlockRef yes = LLVMAppendBasicBlockInContext(context, entry, "true");
        LLVMBasicBlockRef no = LLVMAppendBasicBlockInContext(context, entry, "false");
        LLVMValueRef condition = LLVMBuildLoad2(builder, i32, edge, "which");
        LLVMBuildCondBr(builder, LLVMBuildIsNotNull(builder, condition, ""), yes, no);
        LLVMPositionBuilderAtEnd(builder, yes);
        build_jump(builder, signature, next, successor_args, context, "// true edge");
        LLVMPositionBuilderAtEnd(builder, no);
        build_jump(builder, signature, next, successor_args, context, "// false edge");
    } else
#endif
    {
        build_jump(builder, signature, next, successor_args, context, NULL);
    }
    LLVMPositionBuilderAtEnd(builder, stop);
    LLVMBuildRetVoid(builder);
    LLVMDisposeBuilder(builder);

    char label[64];
    snprintf(label, sizeof label, "block %u (fact mask %u)", pc, known);
    return (NativeBlock)(uintptr_t)native_publish(compiler, module, symbol, label, dump_ir);
}
