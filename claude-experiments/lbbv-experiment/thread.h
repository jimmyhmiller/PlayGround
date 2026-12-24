#ifndef THREAD_H
#define THREAD_H

#include "program.h"

enum { STEP_LIMIT = 100000, CALL_LIMIT = 256 };
typedef struct Version Version;
typedef struct Stack Stack;
typedef struct Frame Frame;
typedef void (*NativeBlock)(State *, Stack *, Frame *, unsigned, int, Value);

struct Frame {
    Value registers[REGISTER_COUNT];
    unsigned continuation;
    unsigned destination;
    unsigned known;
    Version *caller;
};

typedef enum { EXEC_STACK_LIMIT, EXEC_STEP_LIMIT, EXEC_DONE, EXEC_NEXT } Transfer;

struct Stack {
    unsigned peak;
    int remaining;
    NativeBlock *pending;
    Frame *resume_frame;
    unsigned resume_depth;
    unsigned landing;
    Value returned;
    unsigned pc;
    unsigned known;
    Transfer stop;
    Frame frames[CALL_LIMIT + 1];
};

struct Version {
    NativeBlock run;
    unsigned known;
    NativeBlock next[2];
    NativeBlock continuations[FACT_COUNT];
    unsigned continuation_pc;
    unsigned result_destination;
    unsigned saved_facts;
};

/* Calls and returns share one frame protocol in both execution modes. */
static inline __attribute__((always_inline))
Transfer advance(const uint32_t *words, State *state, Frame **current,
                 unsigned *depth, unsigned *peak, unsigned result, Value returned, int defer_return,
                 unsigned *pc, unsigned *known)
{
    unsigned edge = result & EDGE_MASK;
    *known = result >> FACT_SHIFT;
    if (edge == CALL_EDGE) {
        if (*depth == CALL_LIMIT)
            return EXEC_STACK_LIMIT;
        ++*depth;
        if (peak && *depth > *peak)
            *peak = *depth;
        Frame *caller = *current;
        Frame *callee = caller + 1;
        if (!defer_return) {
            callee->continuation = words[TARGET_TRUE];
            callee->destination = words[EXIT_OPERAND];
            callee->known = set_fact(*known, callee->destination, FACT_UNKNOWN);
        }

        unsigned arg = words[CONDITION];
        if (!defer_return)
            callee->registers[0] = caller->registers[arg];
        __builtin_memset_inline(&callee->registers[1], 0,
                                sizeof(Value) * (REGISTER_COUNT - 1));
        *current = callee;
        *known = ((1u << REGISTER_COUNT) - 2) | fact_bits(0, fact_at(*known, arg));
        *pc = words[TARGET_FALSE];
    } else if (edge == RETURN_EDGE) {
        if (!*depth) {
            state->result = returned;
            return EXEC_DONE;
        }
        --*depth;
        Frame *callee = *current;
        Frame *caller = callee - 1;
        if (!defer_return) {
            caller->registers[callee->destination] = returned;
            *known = set_fact(callee->known, callee->destination, (Fact)*known);
            *pc = callee->continuation;
        }
        *current = caller;
    } else {
        *pc = edge ? words[TARGET_TRUE] : words[TARGET_FALSE];
    }
    return EXEC_NEXT;
}

#endif
