import sympy as sp
from methods import bisection, false_position


# Create symbolic variable
x = sp.symbols("x")


# Take function from user
function_input = input("Enter function f(x): ")

# Convert text into a SymPy expression
expression = sp.sympify(function_input)

# Convert SymPy expression into a Python function
f = sp.lambdify(x, expression, "math")


# Take other inputs
a = float(input("Enter lower bound (a): "))
b = float(input("Enter upper bound (b): "))

tolerance = float(input("Enter tolerance: "))
max_iterations = int(input("Enter maximum iterations: "))

# Select method
print("\nChoose Method:")
print("1. Bisection")
print("2. False Position")

choice = input("Enter choice (1 or 2): ")


# Run selected method
if choice == "1":

    root, data = bisection(
        f=f,
        a=a,
        b=b,
        tolerance=tolerance,
        max_iterations=max_iterations
    )

    method_name = "Bisection"

elif choice == "2":

    root, data = false_position(
        f=f,
        a=a,
        b=b,
        tolerance=tolerance,
        max_iterations=max_iterations
    )

    method_name = "False Position"

else:
    print("Invalid choice.")
    exit()


# Display result
print("\n-----------------------------")
print("Method:", method_name)
print("Function:", function_input)
print("Approximate Root:", root)
print("Number of Iterations:", len(data))
print("-----------------------------")


# Display iteration data
print("\nIteration Results:")

for row in data:
    print(row)