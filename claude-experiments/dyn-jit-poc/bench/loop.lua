local total = 0
for i = 0, 100000000 - 1 do total = total + i % 7 end
print(total)
