/* Clang partially evaluates these interpreter handlers with constant type
 * facts. Registers, literals, and their values are symbolic template inputs. */
#include "program.h"

_Static_assert(FACT_UNKNOWN == 0 && FACT_FIXNUM == 1 && FACT_REAL == 2,
               "template suffixes encode abstract operand types");

#define TEMPLATE __attribute__((always_inline))

TEMPLATE void template_literal(State *state, Value *regs, unsigned dst,
                               unsigned lhs, unsigned rhs, uint32_t immediate)
{
    (void)state;
    (void)lhs;
    (void)rhs;
    literal(regs, dst, immediate);
}

#define ADD_TEMPLATE(L, R) \
    TEMPLATE void template_add_##L##_##R(State *state, Value *regs, unsigned dst, \
                                        unsigned lhs, unsigned rhs, uint32_t immediate) \
    { \
        (void)immediate; \
        add(state, regs, dst, lhs, rhs, (Fact)(L), (Fact)(R)); \
    }
#define ADD_ROW(L) ADD_TEMPLATE(L, 0) ADD_TEMPLATE(L, 1) ADD_TEMPLATE(L, 2)
ADD_ROW(0)
ADD_ROW(1)
ADD_ROW(2)

#define EXIT_TEMPLATE(NAME, OPCODE, F) \
    TEMPLATE unsigned template_##NAME##_##F(Value *regs, Value *returned, \
                                            unsigned reg, uint32_t operand) \
    { \
        return exit_edge(OPCODE, regs, returned, reg, operand, (Fact)(F)); \
    }
#define EXIT_ROW(NAME, OPCODE) \
    EXIT_TEMPLATE(NAME, OPCODE, 0) EXIT_TEMPLATE(NAME, OPCODE, 1) EXIT_TEMPLATE(NAME, OPCODE, 2)

EXIT_TEMPLATE(jump, JUMP, 0)
EXIT_TEMPLATE(call, CALL, 0)
EXIT_TEMPLATE(finish, FINISH, 0)
EXIT_ROW(is_fix, IS_FIX)
EXIT_ROW(is_real, IS_REAL)
EXIT_ROW(nonzero, NONZERO)
EXIT_ROW(less_literal, LESS_LITERAL)
