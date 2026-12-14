def recursive_fib(n):
    if n <= 1:
        return n
    return recursive_fib(n - 1) + recursive_fib(n - 2)


def iterative_fib(n):
    a, b = 0, 1
    result = []
    for _ in range(n):
        result.append(a)
        a, b = b, a + b
    return result


n = int(input("Enter number of terms: "))
if n < 0:
    print("Enter a non-negative number.")
else:
    print("Iterative:", iterative_fib(n))
    print("Recursive:", [recursive_fib(i) for i in range(n)])
    print("Iterative: Time O(n), Space O(1) excluding output.")
    print("Recursive: Time O(2^n), Space O(n) recursion stack.")
