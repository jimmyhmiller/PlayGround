def sieve(n):
    flags = [None] * (n + 1); count = 0; i = 2
    while i <= n:
        if not flags[i]:
            count += 1; j = i * i
            while j <= n:
                flags[j] = True; j += i
        i += 1
    return count
c = 0
for k in range(50): c = sieve(1000000)
print(c)
