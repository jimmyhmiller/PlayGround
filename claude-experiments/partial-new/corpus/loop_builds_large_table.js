// inputs: [0, 5, 999]
// max-lines: 40
// A static loop building a 1000-entry table: past LOOP_GROWTH_LIMIT
// elements of data it runs at runtime, rather than becoming a 1000-element
// literal; a short one still unrolls (a 10-entry table folds into main).
var table = [];
for (var i = 0; i < 1000; i++) table.push((i * i) % 7);
var small = [];
for (var j = 0; j < 10; j++) small.push(j * 3);
function main(n) { return table[n] + small[4]; }
