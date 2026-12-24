function point(x, y) { const p = {}; p.x = x; p.y = y; return p; }
function step(p, dx) { p.x = p.x + dx; p.y = p.y - 1; return p; }
function run(n) { const p = point(0, 0); let sum = 0; for (let i = 0; i < n; i++) { step(p, 3); sum += p.x + p.y; } return sum; }
console.log(run(30000000));
