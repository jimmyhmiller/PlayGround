local function point(x, y) local p = {} p.x = x p.y = y return p end
local function step(p, dx) p.x = p.x + dx p.y = p.y - 1 return p end
local function run(n) local p = point(0, 0) local sum = 0 for i = 0, n - 1 do step(p, 3) sum = sum + p.x + p.y end return sum end
print(run(30000000))
