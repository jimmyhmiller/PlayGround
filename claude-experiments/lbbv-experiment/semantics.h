#ifndef SEMANTICS_H
#define SEMANTICS_H

#include <stdint.h>
#include <float.h>
#include <string.h>

enum { REGISTER_COUNT = 5 };
/* Unboxed fixnums occupy the low 32 bits. XOR moves the reserved binary64
 * NaN range onto that space. Guest arithmetic does not expose NaN payloads,
 * so real NaNs in the reserved range use a distinct encoding. */
typedef uint64_t Value;
#define REAL_ENCODING_XOR UINT64_C(0x7ff9000000000000)
_Static_assert(sizeof(double) == sizeof(Value) && DBL_MANT_DIG == 53 &&
               DBL_MAX_EXP == 1024, "guest reals require binary64");
typedef struct State {
    Value reg[REGISTER_COUNT];
    unsigned add_tests;
    Value result;
} State;

/* Abstract values use two disjoint register masks, one per known type. */
typedef enum { FACT_UNKNOWN, FACT_FIXNUM, FACT_REAL, FACT_COUNT } Fact;

static inline __attribute__((always_inline)) unsigned fact_bits(unsigned reg, Fact fact)
{
    switch (fact) {
    case FACT_FIXNUM: return 1u << reg;
    case FACT_REAL: return 1u << (reg + REGISTER_COUNT);
    default: return 0;
    }
}

static inline __attribute__((always_inline)) Fact fact_at(unsigned facts, unsigned reg)
{
    if (facts & fact_bits(reg, FACT_FIXNUM))
        return FACT_FIXNUM;
    if (facts & fact_bits(reg, FACT_REAL))
        return FACT_REAL;
    return FACT_UNKNOWN;
}

static inline __attribute__((always_inline)) unsigned set_fact(unsigned facts, unsigned reg, Fact fact)
{
    unsigned mask = fact_bits(reg, FACT_FIXNUM) | fact_bits(reg, FACT_REAL);
    return (facts & ~mask) | fact_bits(reg, fact);
}

static inline __attribute__((always_inline)) Value fix(uint32_t n)
{
    return n;
}

static inline __attribute__((always_inline)) Value real(double n)
{
    Value bits;
    memcpy(&bits, &n, sizeof bits);
    if ((bits >> 32) == (REAL_ENCODING_XOR >> 32))
        bits = UINT64_C(0x7ff8000000000000);
    return bits ^ REAL_ENCODING_XOR;
}

static inline __attribute__((always_inline)) int value_is_fix(Value value)
{
    return value <= UINT32_MAX;
}

static inline __attribute__((always_inline)) uint32_t as_fix(Value value)
{
    return (uint32_t)value;
}

static inline __attribute__((always_inline)) double as_real(Value value)
{
    double n;
    value ^= REAL_ENCODING_XOR;
    memcpy(&n, &value, sizeof n);
    return n;
}

static inline __attribute__((always_inline)) int is_fix(Value value, Fact fact)
{
    return fact == FACT_UNKNOWN ? value_is_fix(value) : fact == FACT_FIXNUM;
}

static inline __attribute__((always_inline))
int add_is_fix(State *s, Value value, Fact fact)
{
    if (fact == FACT_UNKNOWN)
        ++s->add_tests;
    return is_fix(value, fact);
}

/* These handlers execute in both the interpreter and the native blocks. */
static inline __attribute__((always_inline)) void literal(Value *regs, unsigned dst, uint32_t n)
{
    regs[dst] = fix(n);
}

static inline __attribute__((always_inline))
void add(State *s, Value *regs, unsigned dst, unsigned lhs, unsigned rhs,
         Fact lhs_fact, Fact rhs_fact)
{
    Value a = regs[lhs];
    Value b = regs[rhs];
    int lhs_fix = add_is_fix(s, a, lhs_fact);
    int rhs_fix = add_is_fix(s, b, rhs_fact);
    if (lhs_fix && rhs_fix) {
        regs[dst] = fix(as_fix(a) + as_fix(b));
    } else {
        double x = lhs_fix ? (double)as_fix(a) : as_real(a);
        double y = rhs_fix ? (double)as_fix(b) : as_real(b);
        regs[dst] = real(x + y);
    }
}

static inline __attribute__((always_inline)) int nonzero(Value *regs, unsigned reg, Fact fact)
{
    Value v = regs[reg];
    return is_fix(v, fact) ? as_fix(v) != 0 : as_real(v) != 0;
}

static inline __attribute__((always_inline))
int less_literal(Value *regs, unsigned reg, uint32_t limit, Fact fact)
{
    Value value = regs[reg];
    return is_fix(value, fact) ? as_fix(value) < limit : as_real(value) < (double)limit;
}

static inline __attribute__((always_inline)) void finish(Value *returned, Value *regs, unsigned reg)
{
    *returned = regs[reg];
}

#endif
