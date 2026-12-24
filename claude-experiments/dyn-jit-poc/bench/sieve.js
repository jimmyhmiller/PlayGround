function sieve(n) { const flags = new Array(n + 1).fill(null); let count = 0;
  for (let i = 2; i <= n; i++) if (!flags[i]) { count++; for (let j = i * i; j <= n; j += i) flags[j] = true; } return count; }
let c = 0; for (let k = 0; k < 50; k++) c = sieve(1000000); console.log(c);
