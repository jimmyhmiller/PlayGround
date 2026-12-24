"use strict";
function sumSquares(a: number[]): number {
  let sum = 0.0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    sum += x * x;
  }
  return sum;
}
const a: number[] = [];
for (let i = 0; i < 65536; i++) a.push((i & 63) + 0.5);
let total = 0.0;
for (let r = 0; r < 1024; r++) total += sumSquares(a);
console.log(total);
