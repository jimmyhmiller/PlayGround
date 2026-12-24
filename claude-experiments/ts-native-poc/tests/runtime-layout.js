"use strict";
function sumSquares(values) {
  let total = 0;
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    total += value * value;
  }
  return total;
}
const values = [2, 3];
const alias = values;
if (process.argv.length < 3) {
  alias.push(4);
} else {
  alias.push(true);
}
console.log(sumSquares(values));
