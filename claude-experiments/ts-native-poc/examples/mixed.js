function sumSquares(a) {
  let sum = 0.0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    sum += x * x;
  }
  return sum;
}
const values = [2, true, null, 3];
console.log(sumSquares(values));
