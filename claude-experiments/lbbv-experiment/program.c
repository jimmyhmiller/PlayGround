#define _POSIX_C_SOURCE 200809L
#include "program.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int parse_u32(const char *text, uint32_t limit, uint32_t *result)
{
    if (!text || *text < '0' || *text > '9')
        return 0;
    char *end;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (errno || *end || value > limit)
        return 0;
    *result = (uint32_t)value;
    return 1;
}

static int parse_line(char *line, Program *program)
{
    char *comment = strchr(line, '#');
    if (comment)
        *comment = '\0';
    const char *space = " \t\r\n";
    char *rest;
    const char *op = strtok_r(line, space, &rest);
    if (!op)
        return 1;
    const char *a = strtok_r(NULL, space, &rest);
    const char *b = strtok_r(NULL, space, &rest);
    const char *c = strtok_r(NULL, space, &rest);
    const char *d = strtok_r(NULL, space, &rest);
    if ((d && strcmp(op, "call") && strcmp(op, "less-literal")) || strtok_r(NULL, space, &rest) ||
        program->count == MAX_BLOCKS)
        return 0;

    Block *block = &program->blocks[program->count];
    uint32_t *words = block->words;
    uint32_t x, y, z, continuation;
    const uint32_t reg = REGISTER_COUNT - 1;
    if (!strcmp(op, "literal") || !strcmp(op, "add")) {
        if (words[COUNT] == MAX_INSTRUCTIONS || !parse_u32(a, reg, &x))
            return 0;
        uint32_t *ins = words + HEADER_WORDS + words[COUNT] * INSTRUCTION_WORDS;
        if (!strcmp(op, "literal")) {
            if (c || !parse_u32(b, UINT32_MAX, &y))
                return 0;
            ins[OPCODE] = LITERAL;
            ins[IMMEDIATE] = y;
        } else {
            if (!parse_u32(b, reg, &y) || !parse_u32(c, reg, &z))
                return 0;
            ins[OPCODE] = ADD;
            ins[LHS] = y;
            ins[RHS] = z;
        }
        ins[DST] = x;
        ++words[COUNT];
        return 1;
    }

    if (!strcmp(op, "call")) {
        if (!parse_u32(a, reg, &x) || !parse_u32(b, reg, &y) ||
            !parse_u32(c, MAX_BLOCKS - 1, &z) ||
            !parse_u32(d, MAX_BLOCKS - 1, &continuation))
            return 0;
        words[EXIT] = CALL;
        words[CONDITION] = x;
        words[EXIT_OPERAND] = y;
        block->words[TARGET_FALSE] = z;
        block->words[TARGET_TRUE] = continuation;
    } else if (!strcmp(op, "less-literal")) {
        if (!parse_u32(a, reg, &x) || !parse_u32(b, UINT32_MAX, &y) ||
            !parse_u32(c, MAX_BLOCKS - 1, &z) ||
            !parse_u32(d, MAX_BLOCKS - 1, &continuation))
            return 0;
        words[EXIT] = LESS_LITERAL;
        words[CONDITION] = x;
        words[EXIT_OPERAND] = y;
        words[TARGET_FALSE] = z;
        words[TARGET_TRUE] = continuation;
    } else if (!strcmp(op, "jump")) {
        if (b || !parse_u32(a, MAX_BLOCKS - 1, &x))
            return 0;
        words[EXIT] = JUMP;
        block->words[TARGET_FALSE] = x;
    } else if (!strcmp(op, "return")) {
        if (b || !parse_u32(a, reg, &x))
            return 0;
        words[EXIT] = FINISH;
        words[CONDITION] = x;
    } else if (!strcmp(op, "is-fix") || !strcmp(op, "is-real") || !strcmp(op, "nonzero")) {
        if (!parse_u32(a, reg, &x) || !parse_u32(b, MAX_BLOCKS - 1, &y) ||
            !parse_u32(c, MAX_BLOCKS - 1, &z))
            return 0;
        if (!strcmp(op, "is-fix"))
            words[EXIT] = IS_FIX;
        else if (!strcmp(op, "is-real"))
            words[EXIT] = IS_REAL;
        else
            words[EXIT] = NONZERO;
        words[CONDITION] = x;
        block->words[TARGET_FALSE] = y;
        block->words[TARGET_TRUE] = z;
    } else {
        return 0;
    }
    ++program->count;
    return 1;
}

int load_program(const char *path, Program *program)
{
    FILE *file = fopen(path, "r");
    if (!file) {
        perror(path);
        return 0;
    }
    char *line = NULL;
    size_t capacity = 0;
    unsigned number = 0;
    ssize_t length;
    while ((length = getline(&line, &capacity, file)) >= 0) {
        ++number;
        if (memchr(line, '\0', (size_t)length) || !parse_line(line, program)) {
            fprintf(stderr, "%s:%u: invalid instruction or block limit exceeded\n",
                    path, number);
            free(line);
            fclose(file);
            return 0;
        }
    }
    free(line);
    int read_ok = feof(file);
    fclose(file);
    if (!read_ok || !program->count ||
        (program->count < MAX_BLOCKS && program->blocks[program->count].words[COUNT])) {
        fprintf(stderr, "%s: expected a complete program with a terminator in each block\n",
                path);
        return 0;
    }
    for (unsigned i = 0; i < program->count; ++i) {
        const Block *block = &program->blocks[i];
        unsigned exit = block->words[EXIT];
        if ((exit != FINISH && block->words[TARGET_FALSE] >= program->count) ||
            ((exit == IS_FIX || exit == IS_REAL || exit == NONZERO || exit == CALL || exit == LESS_LITERAL) && block->words[TARGET_TRUE] >= program->count)) {
            fprintf(stderr, "%s: block %u jumps to a nonexistent block\n", path, i);
            return 0;
        }
    }
    /* Checkpoints break the local graph into acyclic spans. Charge the
     * longest possible path up front. Calls and returns start new spans. */
    unsigned char checkpoint[MAX_BLOCKS] = {1};
    for (unsigned i = 0; i < program->count; ++i) {
        const uint32_t *words = program->blocks[i].words;
        switch (words[EXIT]) {
        case CALL:
            checkpoint[words[TARGET_FALSE]] = 1;
            checkpoint[words[TARGET_TRUE]] = 1;
            break;
        case IS_FIX:
        case IS_REAL:
        case NONZERO:
        case LESS_LITERAL:
            if (words[TARGET_TRUE] <= i)
                checkpoint[words[TARGET_TRUE]] = 1;
            /* fall through */
        case JUMP:
            if (words[TARGET_FALSE] <= i)
                checkpoint[words[TARGET_FALSE]] = 1;
            break;
        default:
            break;
        }
    }
    unsigned span[MAX_BLOCKS];
    for (unsigned end = program->count; end; --end) {
        unsigned i = end - 1;
        uint32_t *words = program->blocks[i].words;
        unsigned suffix = 0;
        if (words[EXIT] != FINISH && words[EXIT] != CALL) {
            unsigned last = words[EXIT] == JUMP ? TARGET_FALSE : TARGET_TRUE;
            for (unsigned slot = TARGET_FALSE; slot <= last; ++slot) {
                unsigned successor = words[slot];
                if (!checkpoint[successor] && span[successor] > suffix)
                    suffix = span[successor];
            }
        }
        span[i] = 1 + suffix;
        words[BUDGET_COST] = checkpoint[i] ? span[i] : 0;
    }
    return 1;
}
