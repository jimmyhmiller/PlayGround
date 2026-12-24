function unsafe(a: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    sum += (x + 1) * 2;
  }
  return sum;
}
