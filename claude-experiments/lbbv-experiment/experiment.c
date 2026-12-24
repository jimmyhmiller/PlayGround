#define _DARWIN_C_SOURCE
#define _XOPEN_SOURCE 700
#include "native.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int report_stop(Transfer stop)
{
    if (stop == EXEC_STACK_LIMIT)
        fputs("Guest call stack limit exceeded\n", stderr);
    else if (stop == EXEC_STEP_LIMIT)
        fputs("Guest block step limit exceeded\n", stderr);
    return stop == EXEC_DONE;
}

static int interpret(const Program *program, State *state, Stack *stack)
{
    unsigned pc = ENTRY;
    Frame *frame = stack->frames;
    memcpy(frame->registers, state->reg, sizeof state->reg);
    unsigned depth = 0;
    for (unsigned step = 0; step < STEP_LIMIT; ++step) {
        const Block *block = &program->blocks[pc];
        unsigned ignored;
        Value returned = 0;
        unsigned result = execute_block(state, frame->registers, &returned, block->words, 0);
        Transfer next = advance(block->words, state, &frame, &depth, &stack->peak,
                                result, returned, 0, &pc, &ignored);
        if (next != EXEC_NEXT)
            return report_stop(next);
    }
    return report_stop(EXEC_STEP_LIMIT);
}

enum { MAX_SPECIALIZED = 3, MAX_VERSIONS = MAX_SPECIALIZED + 1 };
typedef struct {
    Version versions[MAX_BLOCKS][REGISTER_COUNT + 1][MAX_VERSIONS];
    unsigned count[MAX_BLOCKS][REGISTER_COUNT + 1];
    unsigned builds;
    NativeCompiler compiler;
    int dump_ir;
    int whole_block;
    const Program *program;
} Jit;

static Version *version(Jit *jit, unsigned pc, unsigned known, unsigned landing)
{
    Version *versions = jit->versions[pc][landing];
    unsigned count = jit->count[pc][landing];
    Version *generic = NULL;
    for (unsigned i = 0; i < count; ++i) {
        if (versions[i].known == known)
            return &versions[i];
        if (versions[i].known == 0)
            generic = &versions[i];
    }

    unsigned specialized = count - (generic != NULL);
    if (specialized == MAX_SPECIALIZED) {
        if (generic)
            return generic;
        known = 0;
    }

    Version *v = &versions[count];
    v->known = known;
    v->run = native_compile(&jit->compiler, v, &jit->program->blocks[pc], jit->builds, pc,
                            known, landing, jit->dump_ir, jit->whole_block);
    if (!v->run) {
        fprintf(stderr, "Could not compile block %u\n", pc);
        return NULL;
    }

    ++jit->count[pc][landing];
    ++jit->builds;
    printf("compile block %u fixnum registers:", pc);
    if (!known)
        fputs(" (generic)", stdout);
    for (unsigned r = 0; r < REGISTER_COUNT; ++r)
        if (fact_at(known, r) == FACT_FIXNUM)
            printf(" r%u", r);
    if (known >> REGISTER_COUNT) {
        fputs(" | real registers:", stdout);
        for (unsigned r = 0; r < REGISTER_COUNT; ++r)
            if (fact_at(known, r) == FACT_REAL)
                printf(" r%u", r);
    }
    putchar('\n');
    return v;
}

static int run_jit(Jit *jit, State *state, Stack *stack)
{
    Version *v = version(jit, ENTRY, 0, 0);
    stack->remaining = STEP_LIMIT;
    Frame *frame = stack->frames;
    memcpy(frame->registers, state->reg, sizeof state->reg);
    unsigned depth = 0;
    Value returned = 0;
    unsigned initial_checks = state->add_tests;
    while (v) {
        v->run(state, stack, frame, depth, stack->remaining, returned);
        if (stack->stop == EXEC_STEP_LIMIT || stack->stop == EXEC_STACK_LIMIT) {
            /* The guest is side-effect free. Replay with exact checks to
             * distinguish a conservative budget exit from a real limit. */
            state->add_tests = initial_checks;
            stack->peak = 0;
            return interpret(jit->program, state, stack);
        }
        if (stack->stop != EXEC_NEXT) {
            /* Used native frames keep their call-site pointer after return. */
            while (stack->peak < CALL_LIMIT && stack->frames[stack->peak + 1].caller)
                ++stack->peak;
            return report_stop(stack->stop);
        }
        v = version(jit, stack->pc, stack->known, stack->landing);
        *stack->pending = v ? v->run : NULL;
        frame = stack->resume_frame;
        depth = stack->resume_depth;
        returned = stack->returned;
    }
    return 0;
}

static int check(Jit *jit, Value input, const char *label, uint32_t selector)
{
    State baseline = {.reg = {input, fix(4), fix(UINT32_MAX), fix(0), fix(selector)}};
    State native = baseline;
    Stack baseline_stack = {0}, native_stack = {0};
    unsigned builds = jit->builds;
    if (!interpret(jit->program, &baseline, &baseline_stack) ||
        !run_jit(jit, &native, &native_stack))
        return 0;
    Value a = baseline.result;
    Value b = native.result;
    int a_fix = value_is_fix(a), b_fix = value_is_fix(b);
    int same = a_fix == b_fix &&
        (a_fix ? as_fix(a) == as_fix(b) : as_real(a) == as_real(b));
    printf("%s: result %.2f, add tag checks %u -> %u, new versions %u\n", label,
           b_fix ? (double)as_fix(b) : as_real(b),
           baseline.add_tests, native.add_tests, jit->builds - builds);
    if (native_stack.peak)
        printf("peak call depth %u\n", native_stack.peak);
    return same && baseline_stack.peak == native_stack.peak;
}

int main(int argc, char **argv)
{
    int dump_ir = 0, single_input = 0, whole_block = 0;
    uint32_t input = 0;
    int arg = 1;
    if (arg < argc && !strcmp(argv[arg], "--dump-ir")) {
        dump_ir = 1;
        ++arg;
    }
    if (arg < argc && !strcmp(argv[arg], "--whole-block")) {
        whole_block = 1;
        ++arg;
    }
    if (arg + 1 < argc && !strcmp(argv[arg], "--fix") &&
        parse_u32(argv[arg + 1], UINT32_MAX, &input)) {
        single_input = 1;
        arg += 2;
    }
    if (argc - arg != 1 || argv[arg][0] == '-') {
        fprintf(stderr, "Usage: %s [--dump-ir] [--whole-block] [--fix N] program.vm\n", argv[0]);
        return EXIT_FAILURE;
    }
    Program program = {0};
    if (!load_program(argv[arg], &program))
        return EXIT_FAILURE;
    Jit jit = {.dump_ir = dump_ir, .whole_block = whole_block, .program = &program};
    if (!native_init(&jit.compiler))
        return EXIT_FAILURE;
    int ok;
    if (single_input) {
        ok = check(&jit, fix(input), "fixnum input", 1);
        unsigned builds = jit.builds;
        ok = ok && check(&jit, fix(input), "fixnum replay", 1) &&
            jit.builds == builds;
    } else {
        ok = check(&jit, fix(2), "fixnum via right", 1) &&
             check(&jit, fix(2), "fixnum via left", 0) &&
             check(&jit, real(2.5), "real via left", 0) &&
             check(&jit, fix(2), "fixnum replay", 1);
    }
    ok = native_dispose(&jit.compiler) && ok;
    if (!ok)
        fputs("Experiment failed\n", stderr);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
