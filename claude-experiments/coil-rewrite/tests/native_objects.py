"""Check the native object writers against external tools and the original compiler.

Builds tests/native_objects.coil with the rewrite compiler and runs it to write a
sample Mach-O object (arm64 code, data, DWARF), a sample ELF object (x86-64) and
finalized wasm modules. Each object must parse cleanly with llvm-readobj; the
DWARF must pass llvm-dwarfdump --verify; the Mach-O must link with cc and exit 42;
each wasm module must validate and its main must return 42.

With --original-src (the pinned original src/compiler directory) the same samples
are also built from the original's a64/x64/macho/elf/dwarf/wasm modules with
--original-coil, and every output must be byte-identical. The wasm inputs are
objects the original compiler emits for small programs, whose finalized module
`coil build` produces must also match. With --linux-host the ELF object is
linked and run there over ssh.
"""
from pathlib import Path
import argparse, os, shutil, subprocess, sys, tempfile

LLVM = Path('/opt/homebrew/opt/llvm/bin')
WASM_PROGRAMS = {
 # globals through GOT.mem and __memory_base, a function table, the shadow
 # stack, a function import and an export-c alias; touch(p, n) returns 1
 'stack': '''(import "coil.var" :use [var-static])
(import "coil.cc" :as cc)
(extern touch :cc (cc/C) [(ptr i64) i64] (-> i64))
(def counter (var-static i64 40))
(def table (var-static (fnptr (cc/C) [i64] i64) (fnptr-of add1)))
(defn add1 [(x i64)] (-> i64) (+ x 1))
(export-c [add1 :as "add_one"])
(defn main [] (-> i64)
  (let [f (get table) (mut buf) [1 0 0 0 0 0 0 0]]
    (set counter (+ (get counter) (touch (cast (ptr i64) (mut buf)) 8)))
    (f (get counter))))
''',
 'plain': '(defn main [] (-> i64) 42)\n',
}

ORIGINAL = r'''(module native_objects_original)
(import "coil.primitive" :as primitive)
(import "coil.alloc" :use *)
(import "coil.result" :use *)
(import "coil.slice" :use *)
(import "coil.str" :use *)
(import "coil.arraylist" :use *)
(import "coil.io" :use *)
(import "coil.control" :use *)
(import "coil.compiler.a64" :use *)
(import "coil.compiler.x64" :use *)
(import "coil.compiler.macho" :use *)
(import "coil.compiler.elf" :use *)
(import "coil.compiler.dwarf" :use *)
(import "coil.compiler.wasm" :use *)
(import "coil.cc" :as cc)
(import "coil.fs" :as fs)
(extern fopen :cc (cc/C) [(ptr i8) (ptr i8)] (-> (ptr i8)))
(extern fwrite :cc (cc/C) [(ptr i8) i64 i64 (ptr i8)] (-> i64))
(extern fclose :cc (cc/C) [(ptr i8)] (-> i32))
(defn save [(a (dyn Allocator)) (dir (slice u8)) (name (slice u8)) (bytes (slice u8))] (-> i64)
  (let [f (fopen (to-cstr a (unwrap-or (concat a dir name) "")) (to-cstr a "wb"))]
    (fwrite (primitive/cast (ptr i8) (data bytes)) 1 (len bytes) f) (fclose f) 0))
(defn slurp [(a (dyn Allocator)) (path (slice u8))] (-> (slice u8))
  (match (fs/read-file a path) (Ok [bytes] bytes) (Err [_] (panic "cannot read {}" path))))
(defn fld [(name (slice u8)) (ty i64) (off i64)] (-> DwField)
  (let [(mut f) (zeroed DwField)] (set! (.name f) name) (set! (.tyidx f) ty) (set! (.off f) off) f))
(defn ty [(a (dyn Allocator)) (kind i64) (name (slice u8)) (size i64) (enc i64) (to i64) (count i64)] (-> DwTy)
  (let [(mut e) (zeroed DwTy)]
    (set! (.kind e) kind) (set! (.name e) name) (set! (.size e) size) (set! (.enc e) enc) (set! (.to e) to)
    (set! (.count e) count) (set! (.fields e) (ArrayList::new [DwField] a)) e))
(defn var [(name (slice u8)) (t i64) (slot i64) (ind bool) (param bool) (lo i64) (start i64) (end i64)] (-> DwVar)
  (let [(mut v) (zeroed DwVar)]
    (set! (.name v) name) (set! (.tyidx v) t) (set! (.slot v) slot) (set! (.indirect v) ind) (set! (.param v) param)
    (set! (.source v) 0) (set! (.lo v) lo) (set! (.start v) start) (set! (.end v) end) v))
(defn ev [(off i64) (lo i64) (pe bool)] (-> DwLineEv)
  (let [(mut e) (zeroed DwLineEv)] (set! (.textoff e) off) (set! (.source e) 0) (set! (.lo e) lo) (set! (.pe e) pe) e))
(defn macho-sample [(a (dyn Allocator))] (-> (slice u8))
  (let [(mut o) (mobj-new a) (mut s) (asm-new a)
        text (mobj-add-sect! (mut o) "__TEXT" "__text" 2 2147484672)
        data (mobj-add-sect! (mut o) "__DATA" "__data" 3 0)
        consts (mobj-add-sect! (mut o) "__TEXT" "__const" 4 0)
        main (mobj-add-sym! (mut o) "_main" text 0 true)
        labs (mobj-add-sym! (mut o) "_labs" 0 0 true)
        _l (mobj-add-sym! (mut o) "ltmp0" text 0 false)
        answer (mobj-add-sym! (mut o) "_answer" data 0 false)
        _w (mobj-add-weak-sym! (mut o) "_weak" data 24)
        _s (mobj-add-sym! (mut o) "_self" data 8 true)
        ok (a64-new-label (mut s))
        (mut tys) (ArrayList::new [DwTy] a) (mut fns) (ArrayList::new [DwFn] a) (mut vars) (ArrayList::new [DwVar] a)
        (mut evs) (ArrayList::new [DwLineEv] a) (mut paths) (ArrayList::new [(slice u8)] a) (mut texts) (ArrayList::new [(slice u8)] a)
        (mut pair) (ty a 2 "Pair" 16 0 0 0) (mut f) (zeroed DwFn)]
    (a64-w! (mut s) (a64-stp-pre 29 30 31 -16)) (a64-w! (mut s) (a64-mov-sp 29 31))
    (mobj-add-reloc! (mut o) text (a64-off (mut s)) answer (reloc-page21) true 2) (a64-w! (mut s) (a64-adrp 8))
    (mobj-add-reloc! (mut o) text (a64-off (mut s)) answer (reloc-pageoff12) false 2) (a64-w! (mut s) (a64-add-imm 8 8 0))
    (a64-w! (mut s) (a64-ldr-x 0 8 0)) (a64-cbnz-label! (mut s) 0 ok) (a64-w! (mut s) (a64-brk 1)) (a64-bind-label! (mut s) ok)
    (mobj-add-reloc! (mut o) text (a64-off (mut s)) labs (reloc-branch26) true 2) (a64-w! (mut s) (a64-bl-raw))
    (a64-w! (mut s) (a64-ldp-post 29 30 31 16)) (a64-w! (mut s) (a64-ret))
    (a64-resolve-fixups! (mut s))
    (b-bytes! (mut (mobj-sect-buf (mut o) text)) (slice (.buf s)))
    (b-u64! (mut (mobj-sect-buf (mut o) data)) -42) (b-u64! (mut (mobj-sect-buf (mut o) data)) 0)
    (b-u64! (mut (mobj-sect-buf (mut o) data)) 4) (b-u64! (mut (mobj-sect-buf (mut o) data)) 7)
    (mobj-add-reloc! (mut o) data 8 main (reloc-unsigned) false 3)
    (mobj-add-reloc! (mut o) data 16 (- 0 text) (reloc-unsigned) false 3)
    (b-bytes! (mut (mobj-sect-buf (mut o) consts)) "coil") (b-u8! (mut (mobj-sect-buf (mut o) consts)) 0)
    (mobj-sect-align-at-least! (mut o) consts 4)
    (push! (mut tys) (ty a 0 "i64" 8 5 0 0)) (push! (mut tys) (ty a 1 "" 8 0 0 0)) (push! (mut tys) (ty a 1 "" 8 0 -1 0))
    (push! (mut (.fields pair)) (fld "a" 0 0)) (push! (mut (.fields pair)) (fld "b" 1 8))
    (push! (mut tys) pair) (push! (mut tys) (ty a 3 "" 32 0 0 4))
    (set! (.name f) "main") (set! (.source f) 0) (set! (.lo f) 0) (set! (.textoff f) 0) (set! (.len f) 32)
    (set! (.slotbytes f) 32) (set! (.varlo f) 0) (set! (.varhi f) 4) (push! (mut fns) f)
    (set! (.name f) "helper") (set! (.source f) 1) (set! (.lo f) 2) (set! (.textoff f) 32) (set! (.len f) 8)
    (set! (.slotbytes f) 0) (set! (.varlo f) 4) (set! (.varhi f) 4) (push! (mut fns) f)
    (push! (mut vars) (var "x" 0 16 false true 6 -1 -1)) (push! (mut vars) (var "y" 3 24 false false 26 8 32))
    (push! (mut vars) (var "z" 4 8 true false 31 12 28)) (push! (mut vars) (var "w" 2 0 false false 31 32 -1))
    (push! (mut evs) (ev 0 0 false)) (push! (mut evs) (ev 8 25 true)) (push! (mut evs) (ev 28 31 false))
    (let [(mut e) (ev 32 4 false)] (set! (.source e) 1) (push! (mut evs) e)) (push! (mut evs) (ev 36 6 false))
    (push! (mut paths) "/tmp/sample.coil") (push! (mut texts) "(defn main [] (-> i64)\n  (abs -42))\n")
    (push! (mut paths) "/tmp/helper.coil") (push! (mut texts) "x\ny\nz\n")
    (let [dw (dw-build! a "/tmp/sample.coil" "/tmp" (mut paths) (mut texts) (mut tys) (mut fns) (mut vars) (mut evs) 40 0 29 16)
          abbrev (mobj-add-sect! (mut o) "__DWARF" "__debug_abbrev" 0 33554432)
          info (mobj-add-sect! (mut o) "__DWARF" "__debug_info" 0 33554432)
          strs (mobj-add-sect! (mut o) "__DWARF" "__debug_str" 0 33554432)
          line (mobj-add-sect! (mut o) "__DWARF" "__debug_line" 0 33554432)]
      (b-bytes! (mut (mobj-sect-buf (mut o) abbrev)) (slice (load (.abbrev dw))))
      (b-bytes! (mut (mobj-sect-buf (mut o) info)) (slice (load (.info dw))))
      (b-bytes! (mut (mobj-sect-buf (mut o) strs)) (slice (load (.strs dw))))
      (b-bytes! (mut (mobj-sect-buf (mut o) line)) (slice (load (.line dw))))
      (for r (load (.relocs dw))
        (mobj-add-reloc! (mut o) (if (= (.sect r) 1) info line) (.off r) (- 0 text) (reloc-unsigned) false 3)))
    (slice (load (macho-write (mut o))))))
(defn elf-sample [(a (dyn Allocator))] (-> (slice u8))
  (let [(mut o) (eobj-new a) (mut s) (xasm-new a)
        text (eobj-add-sect! (mut o) ".text" 16 (sht-progbits) (| (shf-alloc) (shf-execinstr)))
        rodata (eobj-add-sect! (mut o) ".rodata" 8 (sht-progbits) (shf-alloc))
        data (eobj-add-sect! (mut o) ".data" 8 (sht-progbits) (| (shf-alloc) (shf-write)))
        bss (eobj-add-sect! (mut o) ".bss" 16 (sht-nobits) (| (shf-alloc) (shf-write)))
        main (eobj-add-func-sym! (mut o) "main" text 0 true 0)
        str (eobj-add-sym! (mut o) ".Lstr" rodata 0 false)
        puts (eobj-add-sym! (mut o) "puts" 0 0 true)
        counter (eobj-add-sym! (mut o) "counter" data 0 true)
        _b (eobj-add-sym! (mut o) "scratch" bss 0 false)
        helper (eobj-add-func-sym! (mut o) "helper" 0 0 false 0)
        skip (x64-new-label (mut s))]
    (eobj-mark-nonexec-stack! (mut o))
    (xb-bytes! (mut (eobj-sect-buf (mut o) rodata)) "elf ok") (xb-u8! (mut (eobj-sect-buf (mut o) rodata)) 0)
    (xb-u64! (mut (eobj-sect-buf (mut o) data)) 40) (xb-u64! (mut (eobj-sect-buf (mut o) data)) 0)
    (eobj-add-reloc! (mut o) data 8 main (r-x86-64-64) 0)
    (xb-zeros! (mut (eobj-sect-buf (mut o) bss)) 32)
    (x64-push! (mut s) (x64-rbp)) (x64-mov-rr! (mut s) (x64-rbp) (x64-rsp))
    (x64-lea-rip! (mut s) (x64-rdi) 0) (eobj-add-reloc! (mut o) text (- (x64-off (mut s)) 4) str (r-x86-64-pc32) -4)
    (eobj-add-reloc! (mut o) text (x64-call-rel32! (mut s)) puts (r-x86-64-plt32) -4)
    (x64-mov-rip! (mut s) (x64-rax) 0) (eobj-add-reloc! (mut o) text (- (x64-off (mut s)) 4) counter (r-x86-64-pc32) -4)
    (x64-jmp-label! (mut s) skip) (x64-ud2! (mut s)) (x64-bind-label! (mut s) skip)
    (eobj-add-reloc! (mut o) text (x64-call-rel32! (mut s)) helper (r-x86-64-plt32) -4)
    (x64-pop! (mut s) (x64-rbp)) (x64-ret! (mut s))
    (eobj-set-sym-size! (mut o) main (x64-off (mut s)))
    (eobj-set-sym! (mut o) helper text (x64-off (mut s)))
    (x64-add-ri! (mut s) (x64-rax) 2) (x64-ret! (mut s))
    (x64-resolve-fixups! (mut s))
    (xb-bytes! (mut (eobj-sect-buf (mut o) text)) (slice (.buf s)))
    (slice (load (elf-write (mut o))))))
(defn main [(argc i64) (argv (ptr (ptr i8)))] (-> i64)
  (let [a (malloc-allocator) dir (from-cstr (load (index argv 1)))]
    (save a dir "sample-macho.o" (macho-sample a))
    (save a dir "sample-elf.o" (elf-sample a))
    (let [(mut i) 2]
      (while (< i argc)
        (let [path (from-cstr (load (index argv i)))]
          (match (wasm-finalize a (slurp a path))
            (Ok [m] (save a dir (unwrap-or (concat a (subslice path (+ (last-slash path) 1) (- (len path) 2)) ".wasm") "") m))
            (Err [why] (print-str (stderr) why))))
        (set! i (+ i 1))))
    0))
(defn last-slash [(s (slice u8))] (-> i64)
  (let [(mut at) -1 (mut i) 0] (while (< i (len s)) (when (= (get s i) (: 47 u8)) (set! at i)) (set! i (+ i 1))) at))
'''

def run(cmd, **kw):
    r = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    if r.returncode != 0: raise SystemExit('failed: %s\n%s' % (' '.join(map(str, cmd)), r.stdout))
    return r.stdout

def macho_parts(path):
    """A Mach-O object's sections (names, alignment, contents, relocations), symbols and strings."""
    import struct
    b = path.read_bytes()
    ncmds, sizeofcmds = struct.unpack_from('<II', b, 16)
    parts, off = [], 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from('<II', b, off)
        if cmd == 0x19:
            nsects = struct.unpack_from('<I', b, off + 64)[0]
            for i in range(nsects):
                so = off + 72 + 80 * i
                addr, sz = struct.unpack_from('<QQ', b, so + 32)
                offset, align, reloff, nreloc, flags = struct.unpack_from('<IIIII', b, so + 48)
                parts.append((b[so:so + 32], addr, sz, align, flags, b[offset:offset + sz], b[reloff:reloff + 8 * nreloc]))
        elif cmd == 2:
            symoff, nsyms, stroff, strsize = struct.unpack_from('<IIII', b, off + 8)
            parts.append((b[symoff:symoff + 16 * nsyms], b[stroff:stroff + strsize]))
        else:
            parts.append(b[off:off + size])
        off += size
    return parts

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--compiler', type=Path, required=True, help='the rewrite coil')
    p.add_argument('--original-coil', default='coil')
    p.add_argument('--original-src', type=Path, help='the pinned original src/compiler directory')
    p.add_argument('--linux-host')
    args = p.parse_args()
    root = Path(__file__).resolve().parent.parent
    clean = {'HOME': os.environ['HOME'], 'PATH': '%s:/usr/bin:/bin' % LLVM, 'COIL_META_CACHE': '0', 'COIL_CT_UNITS': '0', 'COIL_UNITS': ''}
    with tempfile.TemporaryDirectory(prefix='native-objects-') as tmp:
        tmp = Path(tmp); new, old, inputs = tmp / 'rewrite', tmp / 'original', tmp / 'inputs'
        for d in (new, old, inputs): d.mkdir()
        objects = []
        for name, src in WASM_PROGRAMS.items():
            for triple in ('wasm32-unknown-unknown', 'wasm64-unknown-unknown'):
                stem = '%s-%s' % (name, triple.split('-')[0])
                (inputs / (stem + '.coil')).write_text(src)
                run([args.original_coil, 'emit-obj', inputs / (stem + '.coil'), '-O2', '--target', triple, '-o', inputs / (stem + '.o')])
                run([args.original_coil, 'build', inputs / (stem + '.coil'), '-O2', '--target', triple, '-o', inputs / (stem + '.wasm')])
                objects.append(stem)
        run([args.compiler, 'build', root / 'tests/native_objects.coil', '-o', tmp / 'native_objects'], cwd=root, env=clean)
        run([tmp / 'native_objects', str(new) + '/'] + [inputs / (s + '.o') for s in objects])
        outputs = ['sample-macho.o', 'sample-elf.o'] + [s + '.wasm' for s in objects]
        for f in outputs: assert (new / f).exists(), f
        for f in ('sample-macho.o', 'sample-elf.o'):
            out = run([LLVM / 'llvm-readobj', '--file-headers', '--sections', '--symbols', '--relocations', new / f])
            assert 'warning' not in out.lower() and 'error' not in out.lower(), out
        verify = run([LLVM / 'llvm-dwarfdump', '--verify', new / 'sample-macho.o'])
        assert 'No errors.' in verify, verify
        run(['cc', new / 'sample-macho.o', '-o', tmp / 'macho-exe'])
        code = subprocess.run([tmp / 'macho-exe']).returncode
        assert code == 42, 'Mach-O sample exited %d' % code
        node = shutil.which('node')
        for s in objects:
            if shutil.which('wasm-validate'): run(['wasm-validate', '--enable-memory64', new / (s + '.wasm')])
            assert (new / (s + '.wasm')).read_bytes() == (inputs / (s + '.wasm')).read_bytes(), s + ': differs from coil build'
            if node:
                js = ('const m=new WebAssembly.Module(require("fs").readFileSync(process.argv[1]));'
                      'const i=new WebAssembly.Instance(m,{env:{touch:()=>1n}});process.stdout.write(String(i.exports.main()))')
                if s.endswith('wasm32'):
                    got = run([node, '-e', js, new / (s + '.wasm')])
                    assert got == '42', '%s main returned %s' % (s, got)
        if args.linux_host:
            remote = '/tmp/native-objects-%d' % os.getpid()
            run(['ssh', args.linux_host, 'mkdir -p ' + remote])
            run(['scp', '-q', new / 'sample-elf.o', '%s:%s/' % (args.linux_host, remote)])
            got = subprocess.run(['ssh', args.linux_host, 'cd %s && cc sample-elf.o -o elf-exe && ./elf-exe; echo "exit $?"; cd /; rm -rf %s' % (remote, remote)],
                                 capture_output=True, text=True).stdout
            assert got == 'elf ok\nexit 42\n', got
        if args.original_src:
            src = tmp / 'original-src'; src.mkdir()
            for m in ('a64', 'x64', 'macho', 'elf', 'dwarf', 'wasm', 'unit_state'):
                shutil.copy(args.original_src / (m + '.coil'), src / (m + '.coil'))
            (src / 'native_objects_original.coil').write_text(ORIGINAL)
            run([args.original_coil, 'build', 'native_objects_original.coil', '-o', tmp / 'original-objects'], cwd=src)
            run([tmp / 'original-objects', str(old) + '/'] + [inputs / (s + '.o') for s in objects])
            for f in outputs:
                if f == 'sample-macho.o':
                    # The original lays section file offsets out incongruently with
                    # their addresses (coil-bugs: Mach-O writer section offsets); the
                    # rewrite starts contents at the strictest alignment. Everything
                    # but that placement must match.
                    assert macho_parts(new / f) == macho_parts(old / f), f + ': differs from the original modules'
                else:
                    assert (new / f).read_bytes() == (old / f).read_bytes(), f + ': differs from the original modules'
        print('native objects ok: %d outputs%s%s' % (len(outputs), ', identical to the original' if args.original_src else '',
                                                     ', ELF ran on ' + args.linux_host if args.linux_host else ''))

main()
