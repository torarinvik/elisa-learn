# Repository instructions

- Keep every source file at or below 600 lines. Split larger files by responsibility.
- Organize code into subfolder whenever a folder contains more than 20 files
- Regularly clean up repo to make it look as professional as possible
- Make sure documentation is up to date at all time
- Do not commit temporary scripts or temporary documentation.
- All documentation should strive to be as easy to understand as possible for people that are unfamiliar with the codebase and domain

## Native computation

- Everything is native Elisa: algorithms, training loops, lasting state, and also what runs once or seldom, such as reading files, data sets, histories, configuration and command line tools. That something runs rarely is no reason to write it in Python.
- Python only calls this through the public API and its bindings. A binding may check and convert arguments, call, build the result, hold a handle and pass on a function that the caller wrote. It holds no algorithm, no loop over the work and no state of its own. Without the native code it says what to build and computes nothing itself.
- Python under `src` that does more is unfinished work: replace it, and do not add to it. Tests, examples and benchmarks may be Python programs that use the API. Reference implementations in Python belong to the tests.
- Elisa comes first. Design every interface for Elisa callers, with Elisa's types, enums, error unions, views, generics and effects. The C interface wraps it, and the Python API is a convenience on top for people who do not use Elisa. What C or Python needs never changes the shape of the Elisa code. Code that handles Python objects stays in the binding layer.
- Do not copy a habit of Python, such as its random draws, its rounding or the equality of `1` and `True`, unless it is right for Elisa too. Comparing with an earlier Python version tests a port and does not define the result.

## Training computation

- Python must account for no more than 1% of computation on training paths: calls that train on many steps, examples or environments at once, such as grouped sequences, encoded logs, checked replay schedules and batched environments. Elisa owns the training kernels and computational work, including target preparation, forward and reverse passes, and parameter updates.
- Calls that handle one decision or one small step at a time, for interaction, inference or debugging, are outside the budget, because one crossing from Python costs more than their native work. Keep their Python cost low, give each a training form that meets the budget, and point training code and documentation to that form.
- Profile representative training workloads when changing a training path. Include recurring input packing, validation, target construction, and dispatch. Attribute CPU computation separately from GPU execution and synchronization. A path within the budget still has to be native.

* Use expression based style that can be enforced by the compiler such as loop expressions and block expressions, first see if the built in query language will suffice, if it doesn't use comprehensions like array comprehensions(or any other collection comprehension eg. dict comprehension) or fold comprehension if it evaluates to a single value. When they aren't flexible enough use expression based loops that return a value for both while loops and for loops. If none of them makes sense because of practical reasons a loop that returns void is fine, but you should have a good reason to do so.

* An expression based loop declares its accumulators in its header and yields them either as a single value or tuple, instead of a mutable locals declared before the loop and returned after it; a fixed array starts as `[]`, zero-filled:

```elisa
for place, value in source.enumerate() |totals: f32[COUNT] = [], total: f32 = 0.0| -> totals:
    total <- total + value
    totals[place] <- total
```

* Fill the elements of an array or view with one store into a slice, not with a loop that stores at an index, wherever the store is the better form: for copies, conversions, clearing, arithmetic on each element and updates in place. The store needs no memory of its own, and both lengths must agree, which is checked once. Keep the loop where it does more or reads better: it carries a value from one element to the next, fills several arrays in one pass, leaves elements out or stops early. A new array of its own is a comprehension, and a plain copy of one is `clone()`. Until the installed compiler accepts stores into slices, write the loop.

```elisa
output[0:places.len] <- places                            # copies
output[0:places.len] <- [place * 2 for place in places]   # computes each element
output[:] <- [0 for _ in output]                          # clears
sums[:] += [value * weight for value in values]           # adds to each element
```

* In for loops use iterator based loops rather than indexing whenever iterating over a view/sview, or container. If the object does not have an iterator then use the range based loop. If a collection turns out to not have iteration built in where most languages do, implement it into the compiler. Every collection that has a length, should support iteration eg. for item in collection: ...

* Use modules including submodules with good public/private hygiene, do not allow code to live outside modules unless you have a good reason

* Make sure functions are reasonably sized and no larger than necessary

* Keep total amount of struct fields less than 20, split up and prefer composition when more is needed, ideally keep structs to 10 or less, however if performance and data layouts benefits from larger structs, sensible use of tuples  or struct composition is a good idea.

* Avoid abbreviations, use explicit names eg. instead of mat_expr use matrix_expression.

* Make all code as readable as possible, the code should be easy for people to understand that have no knowledge of the codebase or what the code does

* Use refinement types and dafny style contracts on all code unless they obviously have no use for it.

* Prefer reusable refinement types rather than anonymous refinement types unless they are only to be used once

* Use # for single line comments and """ for multi line comments

* * Prefer zero overhead threading of mutable datatypes instead of of mutable references ´´´elisa

    def foo(an_array: mutable darray[u8]) ->  darray[u8]: ...

    foobar:  mutable darray[u8] = ...

    foobar <- foo(foobar)

    ´´´elisa

* Use block assignments to encapsulate data at ALL times, unless it is absolutely unreasonable

* Use the -Wnever-leak=strict compiler flag with block assignments. Instead of wrapping code in region blocks when it evaluates to void, use a wildcard assignment. Region blocks are used only when needed for ownership reasons. ```elisa

  _ =

  ​	foo = 25

  ​	print(foo) ´´´elisa

* Use implicit return for last expressions in functions

* Always use views rather than pointers unless you have a valid reason to use pointers instead

* Use slices, ranges and iterators, only use direct indexing whenever the forementioned tools are unsuitable.

* Use Elisa's typestate feature whenever it can help to increase correctness.

* Consider carefully whether variables or fields should be individual, tuples, or structs.

* Use enums, const modules and algebraic data types with payloads to make the code safer, more organized and easier to reason about as long as it's zero overhead and doesn't decrease performance.

* If you find yourself using ad-hoc methods or workarounds, implement a new language feature into the Elisa compiler.

* Never "work around" a compiler bug, always fix the Elisa compiler first.

* Never create a function in order to avoid creating a block assignment.

* Whenever the Elisa standard library is lacking features, extend it

* Is any Elisa language feature is half-baked, incomplete or would benefit from increased expressiveness work on the compiler to fix it.

* The Elisa compiler has built in Protocols aka traits to handle basic needs, but whenever there's something lacking consider adding a new built in Protocol or a user defined one in the application code.

* Use Elisa error unions for error handling, it's better to have too much error handling and too many error unions, than to have too little, unless it causes overhead and bloat.

* The use of custom permissions can be useful whenever one wants to track a certain operation at compiler level, in order to increase explicitness and safety. Permissions can be cast into more specific or general ones which can occasionally be useful.

* Follow DRY principle. If certain type predicates including dafny contracts, code snippets or operations are repeated consider refactoring into reusable building blocks.

* Always use Algebraic Effects with static effect handlers instead of the equivalent ad-hoc implementations.
