function weighted(a: number[]): number {
  let result = .5;
  for (let j = 0; j < a.length; j++) {
    const item = a[j];
    result += (item * 2 + j) / 2;
  }
  return result;
}
const data = [1., 2, 3];
const other = data;
console.log(weighted(other));
