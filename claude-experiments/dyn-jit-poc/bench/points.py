class P: pass
def point(x, y):
    p = P(); p.x = x; p.y = y; return p
def step(p, dx):
    p.x = p.x + dx; p.y = p.y - 1; return p
def run(n):
    p = point(0, 0); s = 0; i = 0
    while i < n:
        step(p, 3); s += p.x + p.y; i += 1
    return s
print(run(30000000))
