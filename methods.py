def bisection(f, a, b, tolerance, max_iterations):
    # Check whether the interval contains a root
    if f(a) * f(b) >= 0:
        raise ValueError(
            "Invalid interval: f(a) and f(b) must have opposite signs."
        )

    data = []
    previous_c = None

    for i in range(1, max_iterations + 1):

        c = (a + b) / 2
        fc = f(c)

        if previous_c is None:
            error = None
        else:
            error = abs(c - previous_c)

        data.append({
            "Iteration": i,
            "a": a,
            "b": b,
            "c": c,
            "f(c)": fc,
            "Error": error
        })

        if abs(fc) < tolerance:
            return c, data

        if error is not None and error < tolerance:
            return c, data

        if f(a) * fc < 0:
            b = c
        else:
            a = c

        previous_c = c

    return c, data


# ↓↓↓ Bisection শেষ হওয়ার পরে এখানে False Position code ↓↓↓

def false_position(f, a, b, tolerance, max_iterations):
    # Check whether the interval contains a root
    if f(a) * f(b) >= 0:
        raise ValueError(
            "Invalid interval: f(a) and f(b) must have opposite signs."
        )

    data = []
    previous_c = None

    for i in range(1, max_iterations + 1):

        fa = f(a)
        fb = f(b)

        # False Position formula
        c = (a * fb - b * fa) / (fb - fa)

        fc = f(c)

        if previous_c is None:
            error = None
        else:
            error = abs(c - previous_c)

        data.append({
            "Iteration": i,
            "a": a,
            "b": b,
            "c": c,
            "f(c)": fc,
            "Error": error
        })

        if abs(fc) < tolerance:
            return c, data

        if error is not None and error < tolerance:
            return c, data

        if fa * fc < 0:
            b = c
        else:
            a = c

        previous_c = c

    return c, data