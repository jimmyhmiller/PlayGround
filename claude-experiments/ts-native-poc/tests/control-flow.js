"use strict";
function apply(a, b) {
  if (a < b) {
    return b - a;
  }
  return a + b;
}
let total = 0, count = 0;
while (count < 4) {
  let total = apply(count, 2);
  console.log(total);
  count = count + 1;
}
const a = [];
total += a.push(10) - a.push(20);
console.log(total);
console.log(a[true]);
console.log(4294967297 & 3);
console.log(-2147483649 & 3);
console.log(-0);
console.log(1 / 0);
console.log(-1 / 0);
console.log(0 / 0);
