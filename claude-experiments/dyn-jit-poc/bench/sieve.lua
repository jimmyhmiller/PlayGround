local function sieve(n) local flags = {} local count = 0
  for i = 2, n do if not flags[i] then count = count + 1 local j = i * i while j <= n do flags[j] = true j = j + i end end end return count end
local c = 0 for k = 1, 50 do c = sieve(1000000) end print(c)
