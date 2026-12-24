#ifndef PROGRAM_H
#define PROGRAM_H

#include "semantics.h"

enum { LITERAL, ADD };
enum { JUMP, IS_FIX, NONZERO, FINISH, CALL, LESS_LITERAL, IS_REAL };
enum { COUNT, EXIT, CONDITION, TARGET_FALSE, TARGET_TRUE, EXIT_OPERAND, BUDGET_COST, HEADER_WORDS };
enum { OPCODE, DST, LHS, RHS, IMMEDIATE, INSTRUCTION_WORDS };
enum { MAX_BLOCKS = 64, MAX_INSTRUCTIONS = 16, ENTRY = 0 };
enum { EDGE_MASK = 3, RETURN_EDGE = 2, CALL_EDGE = 3, FACT_SHIFT = 2 };

typedef struct {
    uint32_t words[HEADER_WORDS + MAX_INSTRUCTIONS * INSTRUCTION_WORDS];
} Block;

typedef struct {
    Block blocks[MAX_BLOCKS];
    unsigned count;
} Program;

typedef struct {
    Fact lhs;
    Fact rhs;
    Fact result;
} InstructionFacts;

static inline __attribute__((always_inline)) InstructionFacts instruction_facts(const uint32_t *op, unsigned known)
{
    if (op[OPCODE] == LITERAL)
        return (InstructionFacts){.result = FACT_FIXNUM};
    Fact lhs = fact_at(known, op[LHS]);
    Fact rhs = fact_at(known, op[RHS]);
    Fact result = FACT_UNKNOWN;
    if (lhs == FACT_FIXNUM && rhs == FACT_FIXNUM)
        result = FACT_FIXNUM;
    else if (lhs == FACT_REAL || rhs == FACT_REAL)
        result = FACT_REAL;
    return (InstructionFacts){lhs, rhs, result};
}

static inline __attribute__((always_inline))
unsigned exit_edge(unsigned opcode, Value *regs, Value *returned, unsigned reg,
                   uint32_t operand, Fact fact)
{
    switch (opcode) {
    case JUMP: return 0;
    case IS_FIX: return is_fix(regs[reg], fact);
    case IS_REAL: return !is_fix(regs[reg], fact);
    case NONZERO: return nonzero(regs, reg, fact);
    case LESS_LITERAL: return less_literal(regs, reg, operand, fact);
    case FINISH: finish(returned, regs, reg); return RETURN_EDGE;
    case CALL: return CALL_EDGE;
    default: __builtin_unreachable();
    }
}

int parse_u32(const char *text, uint32_t limit, uint32_t *result);
int load_program(const char *path, Program *program);
unsigned execute_block(State *state, Value *registers, Value *returned, const uint32_t *words, unsigned known);

#endif
