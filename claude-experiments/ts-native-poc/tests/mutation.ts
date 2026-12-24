function sumSquares(a: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    sum += x * x;
  }
  return sum;
}
const values = [1, 2];
const alias = values;
alias[0] = null;
console.log(sumSquares(values));
