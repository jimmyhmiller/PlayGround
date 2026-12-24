#include "thread.h"
#include <stddef.h>

/* Both block construction paths use the interpreter's edge fact rules. */
__attribute__((always_inline))
unsigned execute_exit(unsigned opcode, unsigned reg, unsigned edge, unsigned known)
{
    if (edge == RETURN_EDGE)
        return ((unsigned)fact_at(known, reg) << FACT_SHIFT) | edge;
    if (edge) {
        if (opcode == IS_FIX)
            known = set_fact(known, reg, FACT_FIXNUM);
        else if (opcode == IS_REAL)
            known = set_fact(known, reg, FACT_REAL);
    }
    return (known << FACT_SHIFT) | edge;
}

__attribute__((always_inline))
unsigned execute_block(State *state, Value *regs, Value *returned,
                       const uint32_t *words, unsigned known)
{
    for (unsigned i = 0; i < words[COUNT]; ++i) {
        const uint32_t *op = words + HEADER_WORDS + i * INSTRUCTION_WORDS;
        InstructionFacts facts = instruction_facts(op, known);
        switch (op[OPCODE]) {
        case LITERAL:
            literal(regs, op[DST], op[IMMEDIATE]);
            break;
        case ADD:
            add(state, regs, op[DST], op[LHS], op[RHS], facts.lhs, facts.rhs);
            break;
        }
        known = set_fact(known, op[DST], facts.result);
    }

    unsigned reg = words[CONDITION];
    unsigned edge = exit_edge(words[EXIT], regs, returned, reg, words[EXIT_OPERAND],
                              fact_at(known, reg));
    return execute_exit(words[EXIT], reg, edge, known);
}

typedef unsigned (*BlockBody)(State *, Value *, Value *);

/*
 * Return a linked native successor, or leave the dispatcher enough
 * information to resolve a cold edge or report a terminal outcome.
 */
__attribute__((always_inline))
NativeBlock thread_step(State *state, Stack *stack, Version *version,
                     Frame **frame, unsigned *depth, int *remaining, Value *incoming, unsigned *selected_edge,
                     const uint32_t *words, unsigned landing, BlockBody body)
{
    if (words[BUDGET_COST]) {
        *remaining -= (int)words[BUDGET_COST];
        if (*remaining < 0) {
            stack->stop = EXEC_STEP_LIMIT;
            return NULL;
        }
    }

    if (landing)
        (*frame)->registers[landing - 1] = *incoming;
    Value returned = 0;
    unsigned result = body(state, (*frame)->registers, &returned);
    unsigned edge = result & EDGE_MASK;
    *selected_edge = edge;
    unsigned pc, known;
    Transfer next = advance(words, state, frame, depth, NULL, result, returned, 1, &pc, &known);
    if (next != EXEC_NEXT) {
        stack->stop = next;
        return NULL;
    }

    NativeBlock *link;
    unsigned return_landing = 0;
    if (edge == CALL_EDGE) {
        (*frame)->caller = version;
        *incoming = (*frame - 1)->registers[words[CONDITION]];
        return_landing = 1;
        link = &version->next[0];
        if (*link)
            return *link;
        version->continuation_pc = words[TARGET_TRUE];
        version->result_destination = words[EXIT_OPERAND];
        version->saved_facts = set_fact(result >> FACT_SHIFT, words[EXIT_OPERAND], FACT_UNKNOWN);
    } else if (edge == RETURN_EDGE) {
        Version *caller = (*frame + 1)->caller;
        link = &caller->continuations[result >> FACT_SHIFT];
        *incoming = returned;
        if (*link)
            return *link;
        unsigned destination = caller->result_destination;
        return_landing = destination + 1;
        pc = caller->continuation_pc;
        known = set_fact(caller->saved_facts, destination, (Fact)(result >> FACT_SHIFT));
    } else {
        link = &version->next[edge];
        if (*link)
            return *link;
    }

    stack->pc = pc;
    stack->known = known;
    stack->landing = return_landing;
    stack->returned = return_landing ? *incoming : 0;
    stack->pending = link;
    stack->resume_frame = *frame;
    stack->resume_depth = *depth;
    stack->remaining = *remaining;
    stack->stop = EXEC_NEXT;
    return NULL;
}
