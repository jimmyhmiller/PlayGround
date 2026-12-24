function sumSquares(a: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    sum += x * x;
  }
  return sum;
}
const a = [2, , 3];
const alias: number[] = a as number[];
console.log(sumSquares(alias));
