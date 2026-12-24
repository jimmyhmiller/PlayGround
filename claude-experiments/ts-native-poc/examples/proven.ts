function sumSquares(a: number[]): number {
  let sum = 0.0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    sum += x * x;
  }
  return sum;
}
const values = [1, 2, 3, 4];
const alias = values;
console.log(sumSquares(alias));
