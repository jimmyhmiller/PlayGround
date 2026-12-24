"""Regenerate the llvm-mc-checked encoder cases in tests/native_encoders.coil.

Each case pairs a rewrite.native_a64 / rewrite.native_x64 call with the assembly
it must encode; the expected bytes come from llvm-mc and are written into the
generated region of the test file, so running the tests needs no LLVM tools.
Usage: python3 tests/native_encoders_gen.py [--llvm-mc PATH] [--original-src DIR [--original-coil COIL]]
"""
from pathlib import Path
import argparse, re, shutil, subprocess, tempfile

A64 = {
'a64-moves': [
 ('(a64/movz 1 0x1234 0)', 'movz x1, #0x1234'), ('(a64/movz 2 0xbeef 1)', 'movz x2, #0xbeef, lsl #16'),
 ('(a64/movk 3 0xffff 3)', 'movk x3, #0xffff, lsl #48'), ('(a64/movk 30 7 2)', 'movk x30, #7, lsl #32'),
 ('(a64/movn 4 5 0)', 'movn x4, #5'), ('(a64/mov-reg 0 1)', 'mov x0, x1'), ('(a64/mov-reg 19 30)', 'mov x19, x30'),
 ('(a64/mov-sp 29 31)', 'mov x29, sp'), ('(a64/mov-sp 31 29)', 'mov sp, x29'), ('(a64/mov32 0 1)', 'mov w0, w1'),
 ('(a64/mvn-reg 2 3)', 'mvn x2, x3'), ('(a64/adrp 9)', 'adrp x9, #0')],
'a64-arithmetic': [
 ('(a64/add-imm 0 1 16)', 'add x0, x1, #16'), ('(a64/add-imm 31 31 4095)', 'add sp, sp, #4095'),
 ('(a64/sub-imm 31 31 32)', 'sub sp, sp, #32'), ('(a64/add-imm-lsl12 5 31 1)', 'add x5, sp, #1, lsl #12'),
 ('(a64/sub-imm-lsl12 6 7 2)', 'sub x6, x7, #2, lsl #12'), ('(a64/cmp-imm 3 10)', 'cmp x3, #10'),
 ('(a64/add-reg 0 1 2)', 'add x0, x1, x2'), ('(a64/sub-reg 3 4 5)', 'sub x3, x4, x5'),
 ('(a64/adds-reg 6 7 8)', 'adds x6, x7, x8'), ('(a64/subs-reg 9 10 11)', 'subs x9, x10, x11'),
 ('(a64/cmp-reg 1 2)', 'cmp x1, x2'), ('(a64/cmp-reg32 3 4)', 'cmp w3, w4'), ('(a64/neg 0 1)', 'neg x0, x1'),
 ('(a64/add-ext 31 31 9)', 'add sp, sp, x9'), ('(a64/sub-ext 31 31 10)', 'sub sp, sp, x10'),
 ('(a64/adc 0 1 2)', 'adc x0, x1, x2'), ('(a64/adcs 3 4 5)', 'adcs x3, x4, x5'),
 ('(a64/sbc 6 7 8)', 'sbc x6, x7, x8'), ('(a64/sbcs 9 10 11)', 'sbcs x9, x10, x11'),
 ('(a64/madd 0 1 2 3)', 'madd x0, x1, x2, x3'), ('(a64/msub 4 5 6 7)', 'msub x4, x5, x6, x7'),
 ('(a64/mul 8 9 10)', 'mul x8, x9, x10'), ('(a64/umulh 0 1 2)', 'umulh x0, x1, x2'), ('(a64/smulh 3 4 5)', 'smulh x3, x4, x5'),
 ('(a64/sdiv 0 1 2)', 'sdiv x0, x1, x2'), ('(a64/udiv 3 4 5)', 'udiv x3, x4, x5')],
'a64-logic-shifts': [
 ('(a64/and-reg 0 1 2)', 'and x0, x1, x2'), ('(a64/orr-reg 3 4 5)', 'orr x3, x4, x5'),
 ('(a64/eor-reg 6 7 8)', 'eor x6, x7, x8'), ('(a64/orn-reg 9 10 11)', 'orn x9, x10, x11'), ('(a64/tst-reg 1 2)', 'tst x1, x2'),
 ('(a64/lslv 0 1 2)', 'lslv x0, x1, x2'), ('(a64/lsrv 3 4 5)', 'lsrv x3, x4, x5'), ('(a64/asrv 6 7 8)', 'asrv x6, x7, x8'),
 ('(a64/rorv 9 10 11)', 'rorv x9, x10, x11'), ('(a64/rbit 0 1)', 'rbit x0, x1'), ('(a64/clz 2 3)', 'clz x2, x3'), ('(a64/rev 4 5)', 'rev x4, x5'),
 ('(a64/lsl-imm 0 1 3)', 'lsl x0, x1, #3'), ('(a64/lsl-imm 2 3 63)', 'lsl x2, x3, #63'), ('(a64/lsr-imm 4 5 7)', 'lsr x4, x5, #7'),
 ('(a64/asr-imm 6 7 63)', 'asr x6, x7, #63'), ('(a64/sxtb 0 1)', 'sxtb x0, w1'), ('(a64/sxth 2 3)', 'sxth x2, w3'),
 ('(a64/sxtw 4 5)', 'sxtw x4, w5'), ('(a64/uxtb 6 7)', 'uxtb w6, w7'), ('(a64/uxth 8 9)', 'uxth w8, w9'),
 ('(a64/bfm 2 1 0 1 8 15)', 'ubfx x0, x1, #8, #8')],
'a64-memory': [
 ('(a64/ldr-x 0 1 8)', 'ldr x0, [x1, #8]'), ('(a64/str-x 0 31 16)', 'str x0, [sp, #16]'), ('(a64/ldr-x 30 29 32760)', 'ldr x30, [x29, #32760]'),
 ('(a64/ldr-w 2 3 4)', 'ldr w2, [x3, #4]'), ('(a64/str-w 4 5 8)', 'str w4, [x5, #8]'),
 ('(a64/ldr-h 0 1 2)', 'ldrh w0, [x1, #2]'), ('(a64/str-h 2 3 6)', 'strh w2, [x3, #6]'),
 ('(a64/ldr-b 0 1 3)', 'ldrb w0, [x1, #3]'), ('(a64/str-b 2 31 0)', 'strb w2, [sp]'),
 ('(a64/ldrsb-x 0 1 1)', 'ldrsb x0, [x1, #1]'), ('(a64/ldrsh-x 2 3 2)', 'ldrsh x2, [x3, #2]'), ('(a64/ldrsw-x 4 5 4)', 'ldrsw x4, [x5, #4]'),
 ('(a64/ldr-s 0 1 4)', 'ldr s0, [x1, #4]'), ('(a64/str-s 2 3 8)', 'str s2, [x3, #8]'),
 ('(a64/ldr-d 1 31 8)', 'ldr d1, [sp, #8]'), ('(a64/str-d 4 5 16)', 'str d4, [x5, #16]'),
 ('(a64/ldr-q 2 3 32)', 'ldr q2, [x3, #32]'), ('(a64/str-q 6 31 48)', 'str q6, [sp, #48]'),
 ('(a64/ldst-roff 3 0 1 0 1 2)', 'ldr x0, [x1, x2]'), ('(a64/ldst-roff 0 0 0 3 4 5)', 'strb w3, [x4, x5]'),
 ('(a64/ldst-roff 2 1 1 6 7 8)', 'ldr s6, [x7, x8]'), ('(a64/ldst-roff 1 0 2 9 10 11)', 'ldrsh x9, [x10, x11]'),
 ('(a64/stp-pre 29 30 31 -16)', 'stp x29, x30, [sp, #-16]!'), ('(a64/ldp-post 29 30 31 16)', 'ldp x29, x30, [sp], #16'),
 ('(a64/stp-off 19 20 31 32)', 'stp x19, x20, [sp, #32]'), ('(a64/ldp-off 21 22 29 -64)', 'ldp x21, x22, [x29, #-64]'),
 ('(a64/ldaddal 1 2 3)', 'ldaddal x1, x2, [x3]'), ('(a64/swpal 4 5 6)', 'swpal x4, x5, [x6]'),
 ('(a64/casal 7 8 9)', 'casal x7, x8, [x9]'), ('(a64/ldar 0 1)', 'ldar x0, [x1]'), ('(a64/stlr 2 3)', 'stlr x2, [x3]')],
'a64-control': [
 ('(a64/b-raw)', 'b #0'), ('(a64/bl-raw)', 'bl #0'), ('(a64/bcond-raw a64/EQ)', 'b.eq #0'), ('(a64/bcond-raw a64/LE)', 'b.le #0'),
 ('(a64/cbz-raw 3)', 'cbz x3, #0'), ('(a64/cbnz-raw 4)', 'cbnz x4, #0'), ('(a64/br 16)', 'br x16'), ('(a64/blr 9)', 'blr x9'),
 ('(a64/ret)', 'ret'), ('(a64/brk 1)', 'brk #0x1'), ('(a64/brk 0xf000)', 'brk #0xf000'), ('(a64/nop)', 'nop'),
 ('(a64/csel 0 1 2 a64/NE)', 'csel x0, x1, x2, ne'), ('(a64/csinc 3 4 5 a64/LT)', 'csinc x3, x4, x5, lt'),
 ('(a64/cset 0 a64/EQ)', 'cset x0, eq'), ('(a64/cset 1 a64/HI)', 'cset x1, hi'), ('(a64/cset 2 a64/GE)', 'cset x2, ge'),
 ('(a64/cset 3 a64/LO)', 'cset x3, lo'), ('(a64/cset 4 a64/HS)', 'cset x4, hs'), ('(a64/cset 5 a64/LS)', 'cset x5, ls'),
 ('(a64/cset 6 a64/GT)', 'cset x6, gt'), ('(a64/cset 7 a64/MI)', 'cset x7, mi'), ('(a64/cset 8 a64/VC)', 'cset x8, vc')],
'a64-float': [
 ('(a64/fadd 1 0 1 2)', 'fadd d0, d1, d2'), ('(a64/fadd 0 3 4 5)', 'fadd s3, s4, s5'), ('(a64/fsub 1 6 7 8)', 'fsub d6, d7, d8'),
 ('(a64/fmul 0 9 10 11)', 'fmul s9, s10, s11'), ('(a64/fdiv 1 12 13 14)', 'fdiv d12, d13, d14'),
 ('(a64/fmax 1 0 1 2)', 'fmax d0, d1, d2'), ('(a64/fmin 0 3 4 5)', 'fmin s3, s4, s5'),
 ('(a64/fcmp 1 0 1)', 'fcmp d0, d1'), ('(a64/fcmp 0 2 3)', 'fcmp s2, s3'), ('(a64/fmadd 1 0 1 2 3)', 'fmadd d0, d1, d2, d3'),
 ('(a64/fmadd 0 4 5 6 7)', 'fmadd s4, s5, s6, s7'), ('(a64/scvtf 1 0 1)', 'scvtf d0, x1'), ('(a64/ucvtf 0 2 3)', 'ucvtf s2, x3'),
 ('(a64/fcvtzs 1 0 1)', 'fcvtzs x0, d1'), ('(a64/fcvtzu 0 2 3)', 'fcvtzu x2, s3'),
 ('(a64/fmov-fp-to-x 0 1)', 'fmov x0, d1'), ('(a64/fmov-x-to-fp 1 0)', 'fmov d1, x0'),
 ('(a64/fmov-fp-to-w 2 3)', 'fmov w2, s3'), ('(a64/fmov-w-to-fp 3 2)', 'fmov s3, w2'),
 ('(a64/fcvt-s-to-d 0 1)', 'fcvt d0, s1'), ('(a64/fcvt-d-to-s 2 3)', 'fcvt s2, d3'), ('(a64/fmov-reg 1 0 1)', 'fmov d0, d1'),
 ('(a64/fmov-reg 0 2 3)', 'fmov s2, s3'), ('(a64/fsqrt 1 0 1)', 'fsqrt d0, d1'), ('(a64/fsqrt 0 2 3)', 'fsqrt s2, s3'),
 ('(a64/fp1 1 1 4 5)', 'fabs d4, d5'), ('(a64/fp1 0 8 6 7)', 'frintn s6, s7'), ('(a64/fp1 1 9 8 9)', 'frintp d8, d9'),
 ('(a64/fp1 1 10 10 11)', 'frintm d10, d11'), ('(a64/fp1 0 11 12 13)', 'frintz s12, s13'), ('(a64/fp1 1 12 14 15)', 'frinta d14, d15')],
}

# Forms the arm64 backend added beyond the original encoder set; checked
# against llvm-mc only (the original has no counterpart to compare).
A64_BACKEND = {
'a64-backend-forms': [
 ('(a64/ldst-unscaled 3 0 1 0 1 -8)', 'ldur x0, [x1, #-8]'), ('(a64/ldst-unscaled 3 0 0 2 29 -16)', 'stur x2, [x29, #-16]'),
 ('(a64/ldst-unscaled 0 0 2 3 4 255)', 'ldursb x3, [x4, #255]'), ('(a64/ldst-unscaled 2 1 1 5 6 -256)', 'ldur s5, [x6, #-256]'),
 ('(a64/ldst-unscaled 0 1 3 7 8 17)', 'ldur q7, [x8, #17]'), ('(a64/ldst-unscaled 1 0 0 9 10 3)', 'sturh w9, [x10, #3]'),
 ('(a64/add-lsl 0 1 2 3)', 'add x0, x1, x2, lsl #3'), ('(a64/add-lsl 4 5 6 0)', 'add x4, x5, x6'),
 ('(a64/rev32w 0 1)', 'rev w0, w1'), ('(a64/rev16w 2 3)', 'rev16 w2, w3'), ('(a64/rorv32 4 5 6)', 'ror w4, w5, w6'),
 ('(a64/cbz32-raw 7)', 'cbz w7, #0'), ('(a64/and-low 0 1 1)', 'and x0, x1, #0x1'), ('(a64/and-low 2 3 32)', 'and x2, x3, #0xffffffff'),
 ('(a64/and-low 4 5 63)', 'and x4, x5, #0x7fffffffffffffff'),
 ('(a64/sbfx-low 0 1 8)', 'sbfx x0, x1, #0, #8'), ('(a64/sbfx-low 2 3 1)', 'sbfx x2, x3, #0, #1'), ('(a64/ubfx-low 4 5 24)', 'ubfx x4, x5, #0, #24'),
 ('(a64/ubfx-low 6 7 63)', 'ubfx x6, x7, #0, #63'), ('(a64/dmb-ish)', 'dmb ish'), ('(a64/ldaxr 0 1)', 'ldaxr x0, [x1]'),
 ('(a64/stlxr 2 3 4)', 'stlxr w2, x3, [x4]'), ('(a64/fneg 1 0 1)', 'fneg d0, d1'), ('(a64/fabs 0 2 3)', 'fabs s2, s3'),
 ('(a64/fcsel 1 0 1 2 a64/NE)', 'fcsel d0, d1, d2, ne'), ('(a64/cnt8b 0 1)', 'cnt v0.8b, v1.8b'), ('(a64/addv8b 2 3)', 'addv b2, v3.8b'),
 ('(a64/cset 9 a64/VS)', 'cset x9, vs'), ('(a64/logic-reg 0 1 9 9 11)', 'bic x9, x9, x11'),
 ('(a64/ldstp 1 0 14 15 11 2)', 'stp x14, x15, [x11], #16'), ('(a64/addsub-imm 1 1 1 13 13 1 0)', 'subs x13, x13, #1'),
 ('(- (a64/ldar 9 12) 0x40000000)', 'ldar w9, [x12]'), ('(- (a64/stlr 10 12) 0x40000000)', 'stlr w10, [x12]'),
 ('(- (a64/ldaddal 10 11 12) 0x40000000)', 'ldaddal w10, w11, [x12]'), ('(- (a64/swpal 10 11 12) 0x40000000)', 'swpal w10, w11, [x12]'),
 ('(- (a64/casal 10 11 12) 0x40000000)', 'casal w10, w11, [x12]')],
}

X = 'x64/'
X64 = {
'x64-moves': [
 ('(x64/mov-rr! (mut s) x64/RAX x64/RDI)', 'movq %rdi, %rax'), ('(x64/mov-rr! (mut s) x64/RSP x64/RBP)', 'movq %rbp, %rsp'),
 ('(x64/mov-rr! (mut s) x64/R8 x64/RAX)', 'movq %rax, %r8'), ('(x64/mov-rr! (mut s) x64/RAX x64/R15)', 'movq %r15, %rax'),
 ('(x64/mov-rr! (mut s) x64/R12 x64/R13)', 'movq %r13, %r12'),
 ('(x64/mov-rm! (mut s) x64/RAX x64/RBX 0)', 'movq (%rbx), %rax'), ('(x64/mov-rm! (mut s) x64/RAX x64/RSP 0)', 'movq (%rsp), %rax'),
 ('(x64/mov-rm! (mut s) x64/RAX x64/RBP 0)', 'movq (%rbp), %rax'), ('(x64/mov-rm! (mut s) x64/RAX x64/R12 0)', 'movq (%r12), %rax'),
 ('(x64/mov-rm! (mut s) x64/RAX x64/R13 0)', 'movq (%r13), %rax'), ('(x64/mov-rm! (mut s) x64/RAX x64/RBP -8)', 'movq -8(%rbp), %rax'),
 ('(x64/mov-rm! (mut s) x64/RAX x64/RBP 127)', 'movq 127(%rbp), %rax'), ('(x64/mov-rm! (mut s) x64/RAX x64/RBP 128)', 'movq 128(%rbp), %rax'),
 ('(x64/mov-rm! (mut s) x64/RAX x64/RBP -128)', 'movq -128(%rbp), %rax'), ('(x64/mov-rm! (mut s) x64/RAX x64/RBP -129)', 'movq -129(%rbp), %rax'),
 ('(x64/mov-rm! (mut s) x64/R9 x64/RSP 4096)', 'movq 4096(%rsp), %r9'), ('(x64/mov-rm! (mut s) x64/R14 x64/R12 -4096)', 'movq -4096(%r12), %r14'),
 ('(x64/mov-mr! (mut s) x64/RBP -16 x64/RDX)', 'movq %rdx, -16(%rbp)'), ('(x64/mov-mr! (mut s) x64/R12 24 x64/R10)', 'movq %r10, 24(%r12)'),
 ('(x64/movzx8-rm! (mut s) x64/RAX x64/RBP -1)', 'movzbq -1(%rbp), %rax'), ('(x64/movsx8-rm! (mut s) x64/RAX x64/RBP -1)', 'movsbq -1(%rbp), %rax'),
 ('(x64/movzx16-rm! (mut s) x64/RCX x64/RBP -2)', 'movzwq -2(%rbp), %rcx'), ('(x64/movsx16-rm! (mut s) x64/RCX x64/RBP -2)', 'movswq -2(%rbp), %rcx'),
 ('(x64/mov32-rm! (mut s) x64/RDX x64/RBP -4)', 'movl -4(%rbp), %edx'), ('(x64/mov32-rm! (mut s) x64/R10 x64/R12 16)', 'movl 16(%r12), %r10d'),
 ('(x64/movsx32-rm! (mut s) x64/RDX x64/RBP -4)', 'movslq -4(%rbp), %rdx'), ('(x64/movsx32-rm! (mut s) x64/R8 x64/R13 0)', 'movslq (%r13), %r8'),
 ('(x64/mov8-mr! (mut s) x64/RBP -1 x64/RAX)', 'movb %al, -1(%rbp)'), ('(x64/mov8-mr! (mut s) x64/RBP -1 x64/RSI)', 'movb %sil, -1(%rbp)'),
 ('(x64/mov8-mr! (mut s) x64/RBP -1 x64/RDI)', 'movb %dil, -1(%rbp)'), ('(x64/mov8-mr! (mut s) x64/RBP -1 x64/R9)', 'movb %r9b, -1(%rbp)'),
 ('(x64/mov8-mr! (mut s) x64/R12 3 x64/RSP)', 'movb %spl, 3(%r12)'),
 ('(x64/mov16-mr! (mut s) x64/RBP -2 x64/RCX)', 'movw %cx, -2(%rbp)'), ('(x64/mov16-mr! (mut s) x64/R12 8 x64/R9)', 'movw %r9w, 8(%r12)'),
 ('(x64/mov32-mr! (mut s) x64/RBP -4 x64/RDX)', 'movl %edx, -4(%rbp)'), ('(x64/mov32-mr! (mut s) x64/RSP 200 x64/R11)', 'movl %r11d, 200(%rsp)'),
 ('(x64/lea! (mut s) x64/RAX x64/RBP -32)', 'leaq -32(%rbp), %rax'), ('(x64/lea! (mut s) x64/R11 x64/RSP 8)', 'leaq 8(%rsp), %r11'),
 ('(x64/lea! (mut s) x64/R13 x64/R13 0)', 'leaq (%r13), %r13'), ('(x64/lea-rip! (mut s) x64/RDI 0)', 'leaq 0(%rip), %rdi'),
 ('(x64/lea-rip! (mut s) x64/R9 16)', 'leaq 16(%rip), %r9'), ('(x64/mov-rip! (mut s) x64/RAX 0)', 'movq 0(%rip), %rax'),
 ('(x64/mov-rip! (mut s) x64/R12 -8)', 'movq -8(%rip), %r12'),
 ('(x64/mov-imm! (mut s) x64/RAX 0)', 'xorl %eax, %eax'), ('(x64/mov-imm! (mut s) x64/R8 0)', 'xorl %r8d, %r8d'),
 ('(x64/mov-imm! (mut s) x64/RAX 1)', 'movl $1, %eax'), ('(x64/mov-imm! (mut s) x64/R9 7)', 'movl $7, %r9d'),
 ('(x64/mov-imm! (mut s) x64/RCX 4294967295)', 'movl $4294967295, %ecx'), ('(x64/mov-imm! (mut s) x64/RAX -1)', 'movq $-1, %rax'),
 ('(x64/mov-imm! (mut s) x64/R11 -2147483648)', 'movq $-2147483648, %r11'),
 ('(x64/mov-imm! (mut s) x64/RAX 4294967296)', 'movabsq $4294967296, %rax'), ('(x64/mov-imm! (mut s) x64/RBX -2147483649)', 'movabsq $-2147483649, %rbx'),
 ('(x64/mov-imm64! (mut s) x64/R10 123456789012345)', 'movabsq $123456789012345, %r10')],
'x64-alu': [
 ('(x64/add-rr! (mut s) x64/RAX x64/RSI)', 'addq %rsi, %rax'), ('(x64/sub-rr! (mut s) x64/RAX x64/RSI)', 'subq %rsi, %rax'),
 ('(x64/and-rr! (mut s) x64/RAX x64/RSI)', 'andq %rsi, %rax'), ('(x64/or-rr! (mut s) x64/RAX x64/RSI)', 'orq %rsi, %rax'),
 ('(x64/xor-rr! (mut s) x64/RAX x64/RSI)', 'xorq %rsi, %rax'), ('(x64/cmp-rr! (mut s) x64/RAX x64/RSI)', 'cmpq %rsi, %rax'),
 ('(x64/add-rr! (mut s) x64/R8 x64/R9)', 'addq %r9, %r8'), ('(x64/xor-rr! (mut s) x64/R15 x64/RCX)', 'xorq %rcx, %r15'),
 ('(x64/add-ri! (mut s) x64/RSP 64)', 'addq $64, %rsp'), ('(x64/sub-ri! (mut s) x64/RSP 64)', 'subq $64, %rsp'),
 ('(x64/cmp-ri! (mut s) x64/RAX 0)', 'cmpq $0, %rax'), ('(x64/and-ri! (mut s) x64/RAX 255)', 'andq $255, %rax'),
 ('(x64/sub-ri! (mut s) x64/R12 4096)', 'subq $4096, %r12'), ('(x64/add-ri! (mut s) x64/RAX 1000)', 'addq $1000, %rax'),
 ('(x64/cmp-ri! (mut s) x64/RBX 100000)', 'cmpq $100000, %rbx'), ('(x64/add-ri! (mut s) x64/R9 -128)', 'addq $-128, %r9'),
 ('(x64/alu-ri! (mut s) 1 x64/RAX 4096)', 'orq $4096, %rax'), ('(x64/alu-ri! (mut s) 6 x64/RDX -2147483648)', 'xorq $-2147483648, %rdx'),
 ('(x64/neg! (mut s) x64/RAX)', 'negq %rax'), ('(x64/neg! (mut s) x64/R9)', 'negq %r9'), ('(x64/not! (mut s) x64/RBX)', 'notq %rbx'),
 ('(x64/not! (mut s) x64/R10)', 'notq %r10'), ('(x64/imul-rr! (mut s) x64/RAX x64/RCX)', 'imulq %rcx, %rax'),
 ('(x64/imul-rr! (mut s) x64/R8 x64/R9)', 'imulq %r9, %r8'), ('(x64/imul-rr! (mut s) x64/R12 x64/RAX)', 'imulq %rax, %r12'),
 ('(x64/mul-wide! (mut s) x64/RCX true)', 'imulq %rcx'), ('(x64/mul-wide! (mut s) x64/R11 false)', 'mulq %r11'),
 ('(x64/cqo! (mut s))', 'cqto'), ('(x64/idiv! (mut s) x64/RCX)', 'idivq %rcx'), ('(x64/idiv! (mut s) x64/R11)', 'idivq %r11'),
 ('(x64/div! (mut s) x64/R10)', 'divq %r10'), ('(x64/div! (mut s) x64/RAX)', 'divq %rax'),
 ('(x64/lzcnt! (mut s) x64/RAX x64/RCX)', 'lzcntq %rcx, %rax'), ('(x64/tzcnt! (mut s) x64/R8 x64/RDX)', 'tzcntq %rdx, %r8'),
 ('(x64/popcnt! (mut s) x64/RSI x64/R13)', 'popcntq %r13, %rsi'), ('(x64/bswap! (mut s) x64/RAX)', 'bswapq %rax'),
 ('(x64/bswap! (mut s) x64/R14)', 'bswapq %r14'),
 ('(x64/shl-cl! (mut s) x64/RAX)', 'shlq %cl, %rax'), ('(x64/shr-cl! (mut s) x64/RAX)', 'shrq %cl, %rax'),
 ('(x64/sar-cl! (mut s) x64/RAX)', 'sarq %cl, %rax'), ('(x64/rol-cl! (mut s) x64/R9)', 'rolq %cl, %r9'),
 ('(x64/ror-cl! (mut s) x64/RDX)', 'rorq %cl, %rdx'), ('(x64/shl-imm! (mut s) x64/RAX 3)', 'shlq $3, %rax'),
 ('(x64/shr-imm! (mut s) x64/R12 32)', 'shrq $32, %r12'), ('(x64/sar-imm! (mut s) x64/R11 63)', 'sarq $63, %r11'),
 ('(x64/setcc! (mut s) x64/CC-E x64/RAX)', 'sete %al'), ('(x64/setcc! (mut s) x64/CC-L x64/RSI)', 'setl %sil'),
 ('(x64/setcc! (mut s) x64/CC-A x64/R10)', 'seta %r10b'), ('(x64/setcc! (mut s) x64/CC-NE x64/RDI)', 'setne %dil'),
 ('(x64/setcc! (mut s) x64/CC-B x64/RCX)', 'setb %cl'), ('(x64/setcc! (mut s) x64/CC-AE x64/RDX)', 'setae %dl'),
 ('(x64/setcc! (mut s) x64/CC-BE x64/RBX)', 'setbe %bl'), ('(x64/setcc! (mut s) x64/CC-P x64/R8)', 'setp %r8b'),
 ('(x64/setcc! (mut s) x64/CC-NP x64/RAX)', 'setnp %al'), ('(x64/setcc! (mut s) x64/CC-GE x64/RAX)', 'setge %al'),
 ('(x64/setcc! (mut s) x64/CC-LE x64/RAX)', 'setle %al'), ('(x64/setcc! (mut s) x64/CC-G x64/RAX)', 'setg %al'),
 ('(x64/setcc! (mut s) (x64/invert x64/CC-E) x64/RAX)', 'setne %al'),
 ('(x64/movzx8-rr! (mut s) x64/RAX x64/RAX)', 'movzbq %al, %rax'), ('(x64/movzx8-rr! (mut s) x64/RBX x64/RSI)', 'movzbq %sil, %rbx'),
 ('(x64/cmovcc! (mut s) x64/CC-NE x64/RAX x64/RCX)', 'cmovneq %rcx, %rax'), ('(x64/cmovcc! (mut s) x64/CC-L x64/R9 x64/R12)', 'cmovlq %r12, %r9'),
 ('(x64/test-rr! (mut s) x64/RAX x64/RAX)', 'testq %rax, %rax'), ('(x64/test-rr! (mut s) x64/R8 x64/R9)', 'testq %r9, %r8')],
'x64-control': [
 ('(x64/push! (mut s) x64/RBP)', 'pushq %rbp'), ('(x64/push! (mut s) x64/R13)', 'pushq %r13'),
 ('(x64/pop! (mut s) x64/RBP)', 'popq %rbp'), ('(x64/pop! (mut s) x64/R15)', 'popq %r15'),
 ('(x64/ret! (mut s))', 'retq'), ('(x64/leave! (mut s))', 'leave'), ('(x64/ud2! (mut s))', 'ud2'), ('(x64/nop! (mut s))', 'nop'),
 ('(x64/call-r! (mut s) x64/RAX)', 'callq *%rax'), ('(x64/call-r! (mut s) x64/R11)', 'callq *%r11'),
 ('(x64/jmp-r! (mut s) x64/RAX)', 'jmpq *%rax'), ('(x64/jmp-r! (mut s) x64/R12)', 'jmpq *%r12'),
 ('(x64/lock-xadd! (mut s) x64/RDI 0 x64/RAX)', 'lock xaddq %rax, (%rdi)'), ('(x64/lock-xadd! (mut s) x64/R12 8 x64/R9)', 'lock xaddq %r9, 8(%r12)'),
 ('(x64/xchg-mr! (mut s) x64/RDI 0 x64/RAX)', 'xchgq %rax, (%rdi)'), ('(x64/xchg-mr! (mut s) x64/RBP -8 x64/R10)', 'xchgq %r10, -8(%rbp)'),
 ('(x64/lock-cmpxchg! (mut s) x64/RDI 0 x64/RCX)', 'lock cmpxchgq %rcx, (%rdi)'), ('(x64/lock-cmpxchg! (mut s) x64/R13 0 x64/R8)', 'lock cmpxchgq %r8, (%r13)'),
 ('(x64/mfence! (mut s))', 'mfence'), ('(x64/lock! (mut s))', 'lock'),
 ('(x64/lea32! (mut s) x64/RBX x64/RSP 0)', '{disp32} leaq 0(%rsp), %rbx'), ('(x64/lea32! (mut s) x64/RBX x64/RSP 4096)', 'leaq 4096(%rsp), %rbx')],
'x64-sse': [
 ('(x64/movs-rr! (mut s) true 0 1)', 'movsd %xmm1, %xmm0'), ('(x64/movs-rr! (mut s) false 0 1)', 'movss %xmm1, %xmm0'),
 ('(x64/movs-rr! (mut s) true 8 9)', 'movsd %xmm9, %xmm8'), ('(x64/movs-rm! (mut s) true 0 x64/RBP -8)', 'movsd -8(%rbp), %xmm0'),
 ('(x64/movs-mr! (mut s) true x64/RBP -8 0)', 'movsd %xmm0, -8(%rbp)'), ('(x64/movs-rm! (mut s) false 3 x64/RSP 16)', 'movss 16(%rsp), %xmm3'),
 ('(x64/movs-rm! (mut s) true 12 x64/R12 0)', 'movsd (%r12), %xmm12'), ('(x64/movs-mr! (mut s) false x64/R13 4 10)', 'movss %xmm10, 4(%r13)'),
 ('(x64/adds! (mut s) true 0 1)', 'addsd %xmm1, %xmm0'), ('(x64/subs! (mut s) true 0 1)', 'subsd %xmm1, %xmm0'),
 ('(x64/muls! (mut s) true 0 1)', 'mulsd %xmm1, %xmm0'), ('(x64/divs! (mut s) true 0 1)', 'divsd %xmm1, %xmm0'),
 ('(x64/adds! (mut s) false 0 1)', 'addss %xmm1, %xmm0'), ('(x64/subs! (mut s) false 2 11)', 'subss %xmm11, %xmm2'),
 ('(x64/muls! (mut s) false 9 3)', 'mulss %xmm3, %xmm9'), ('(x64/divs! (mut s) false 4 5)', 'divss %xmm5, %xmm4'),
 ('(x64/sqrts! (mut s) true 0 1)', 'sqrtsd %xmm1, %xmm0'), ('(x64/sqrts! (mut s) false 8 15)', 'sqrtss %xmm15, %xmm8'),
 ('(x64/ucomis! (mut s) true 0 1)', 'ucomisd %xmm1, %xmm0'), ('(x64/ucomis! (mut s) false 0 1)', 'ucomiss %xmm1, %xmm0'),
 ('(x64/ucomis! (mut s) true 2 9)', 'ucomisd %xmm9, %xmm2'),
 ('(x64/cvtsi2s! (mut s) true 0 x64/RAX)', 'cvtsi2sdq %rax, %xmm0'), ('(x64/cvtsi2s! (mut s) false 3 x64/R10)', 'cvtsi2ssq %r10, %xmm3'),
 ('(x64/cvtts2si! (mut s) true x64/RAX 0)', 'cvttsd2siq %xmm0, %rax'), ('(x64/cvtts2si! (mut s) false x64/R11 4)', 'cvttss2siq %xmm4, %r11'),
 ('(x64/cvts2s! (mut s) true 0 1)', 'cvtsd2ss %xmm1, %xmm0'), ('(x64/cvts2s! (mut s) false 0 1)', 'cvtss2sd %xmm1, %xmm0'),
 ('(x64/movq-xr! (mut s) 0 x64/RAX)', 'movq %rax, %xmm0'), ('(x64/movq-xr! (mut s) 10 x64/R9)', 'movq %r9, %xmm10'),
 ('(x64/movq-rx! (mut s) x64/RAX 0)', 'movq %xmm0, %rax'), ('(x64/movq-rx! (mut s) x64/R12 11)', 'movq %xmm11, %r12'),
 ('(x64/xorps! (mut s) 0 0)', 'xorps %xmm0, %xmm0'), ('(x64/xorps! (mut s) 8 9)', 'xorps %xmm9, %xmm8')],
}

def encode(lines, triple, mc, attrs):
    out = subprocess.run([mc, '-triple=' + triple, '-show-encoding'] + attrs, input='\n'.join(lines) + '\n',
                         capture_output=True, text=True, check=True).stdout
    found = [m.group(1) for m in re.finditer(r'encoding: \[([^\]]*)\]', out)]
    if len(found) != len(lines): raise SystemExit('llvm-mc returned %d encodings for %d lines:\n%s' % (len(found), len(lines), out))
    return [[int(b, 16) for b in f.split(',')] for f in found]

def render(mc):
    parts = []
    for name, cases in list(A64.items()) + list(A64_BACKEND.items()):
        codes = encode([asm for _, asm in cases], 'aarch64-apple-darwin', mc, ['-mattr=+lse'])
        body = '\n'.join('  (word! %s "%s" 0x%08x)' % (call, asm, b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24)
                         for (call, asm), b in zip(cases, codes))
        parts.append('(deftest %s\n%s)' % (name, body))
    for name, cases in X64.items():
        codes = encode([asm for _, asm in cases], 'x86_64-unknown-linux-gnu', mc, [])
        body = '\n'.join('    %s (emits! (mut (.buf s)) "%s" [%s])' % (call, asm, ' '.join('0x%02x' % v for v in b))
                         for (call, asm), b in zip(cases, codes))
        parts.append('(deftest %s\n  (let [(mut s) (x64/new (malloc-allocator))]\n%s\n    (x64/free-asm! (mut s))))' % (name, body))
    return '\n'.join(parts)

ORIGINAL = """(module encoders_original)
(import "coil.primitive" :as primitive)
(import "coil.alloc" :use *)
(import "coil.arraylist" :use *)
(import "coil.io" :use *)
(import "coil.compiler.a64" :use *)
(import "coil.compiler.x64" :use *)
(defn word [(w i64)] (-> i64) (println "{:x}" (& w 4294967295)) 0)
(defn flush [(s (mut XAsm))] (-> i64)
  (for b (.buf s) (print "{:x} " b)) (println "") (set! (.len (.buf s)) 0) 0)
(defn main [] (-> i64)
  (let [(mut s) (xasm-new (malloc-allocator))]
%s
    0))
"""

def original_call(call):
    call = re.sub(r'a64/(EQ|NE|HS|LO|MI|VC|HI|LS|GE|LT|GT|LE)\b', lambda m: '(cond-%s)' % m.group(1).lower(), call)
    call = re.sub(r'x64/CC-(\w+)', lambda m: '(x64-cc-%s)' % m.group(1).lower(), call)
    call = re.sub(r'x64/(R\w+)', lambda m: '(x64-%s)' % m.group(1).lower(), call)
    return call.replace('a64/invert', 'cond-invert').replace('x64/invert', 'x64-cc-inv').replace('a64/', 'a64-').replace('x64/', 'x64-')

def check_original(src, coil, mc):
    """Build the original compiler's a64/x64 modules and require the llvm-mc bytes from them too."""
    lines, want = [], []
    for name, cases in A64.items():
        codes = encode([asm for _, asm in cases], 'aarch64-apple-darwin', mc, ['-mattr=+lse'])
        lines += ['    (word %s)' % original_call(c) for c, _ in cases]; want += [(a, '%x' % (b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24)) for (_, a), b in zip(cases, codes)]
    for name, cases in X64.items():
        codes = encode([asm for _, asm in cases], 'x86_64-unknown-linux-gnu', mc, [])
        lines += ['    %s (flush (mut s))' % original_call(c) for c, _ in cases]; want += [(a, ' '.join('%x' % v for v in b)) for (_, a), b in zip(cases, codes)]
    with tempfile.TemporaryDirectory() as tmp:
        for m in ('a64', 'x64'): shutil.copy(Path(src) / (m + '.coil'), Path(tmp) / (m + '.coil'))
        (Path(tmp) / 'encoders_original.coil').write_text(ORIGINAL % '\n'.join(lines))
        subprocess.run([coil, 'build', 'encoders_original.coil', '-o', 'encoders'], cwd=tmp, check=True)
        got = subprocess.run([str(Path(tmp) / 'encoders')], capture_output=True, text=True, check=True).stdout.split('\n')
    bad = [(asm, g, w) for (asm, w), g in zip(want, got) if g.strip() != w]
    for asm, g, w in bad: print('original %s: %s, llvm-mc %s' % (asm, g, w))
    if bad or len(got) < len(want): raise SystemExit('the original encoders disagree with llvm-mc')
    print('the original encoders match llvm-mc on all %d cases' % len(want))

p = argparse.ArgumentParser(); p.add_argument('--llvm-mc', default='/opt/homebrew/opt/llvm/bin/llvm-mc')
p.add_argument('--original-src', help='also check the original compiler\'s src/compiler a64/x64 modules against the same bytes')
p.add_argument('--original-coil', default='coil'); args = p.parse_args()
if args.original_src: check_original(args.original_src, args.original_coil, args.llvm_mc)
path = Path(__file__).with_name('native_encoders.coil'); text = path.read_text()
begin, end = ';; BEGIN GENERATED by tests/native_encoders_gen.py\n', ';; END GENERATED\n'
head, rest = text.split(begin); _, tail = rest.split(end)
path.write_text(head + begin + render(args.llvm_mc) + '\n' + end + tail)
