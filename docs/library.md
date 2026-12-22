# The native library

Elisa Learn's ridge learner can be used without Python: from an Elisa
program, or from any language that can call C. It fits a linear map to rows
of features and responses, a few rows at a time. It can stop, save what it
has learned, and carry on later in another process or another language.

This library holds the ridge learner only. The networks, policies and
estimators described elsewhere in this documentation are still called from
Python.

## Build and test

You need a C compiler and `elisac-stage1`.

```sh
make library                # the library, a static archive and a C header
make test-library PYTHON=   # Elisa and C callers, with no Python at all
make test-library           # the same, and the Python binding against both
```

`make library` writes `build/elisa_learn.h`, `build/libelisa_learn.a` and the
shared library that the Python binding loads. The compiler generates the
header from [`elisa_learn.elisa`](../src/interface/elisa_learn.elisa), so the
two cannot disagree. The library needs only the system's C library.

## From C

The caller owns all memory. A learner is an array of 5 counts and an array of
`double` cells, whose size `elisa_learn_ridge_cells` gives:

```c
#include "elisa_learn.h"

uint64_t counts[5];
size_t size = elisa_learn_ridge_cells(2, 1);           /* 2 features, 1 output */
double *cells = malloc(size * sizeof *cells);
elisa_learn_ridge_begin(counts, 5, cells, size, 2, 1, 1.0);  /* a penalty of 1 */

double features[] = {1, 2, 3, 4}, responses[] = {5, 11}, means[2];
elisa_learn_ridge_observe(counts, 5, cells, size, features, 4, responses, 2, NULL);
elisa_learn_ridge_solve(counts, 5, cells, size);
elisa_learn_ridge_predict(counts, 5, cells, size, features, 4, means, 2);
elisa_learn_ridge_save(counts, 5, cells, size, "learner.ridge");
```

Check every returned status. The comment at the top of `elisa_learn.elisa`
is the contract: who owns what, what may overlap, which calls may run at the
same time, how to cancel an update, and what a new version may change.
[`ridge_consumer.c`](../tests/interface/ridge_consumer.c) is a complete
program.

## From Elisa

Include `src/estimation/ridge_checkpoint.elisa` and lend `RidgeLearner` two
arrays. [`ridge_direct.elisa`](../tests/interface/ridge_direct.elisa) trains,
saves, resumes and evaluates one.

## From Python

```python
from array import array
from elisa_learn.estimation import RidgeLearner

learner = RidgeLearner(width=2, outputs=1, penalty=1.0)
learner.observe(array("d", [1, 2, 3, 4]), array("d", [5, 11]))
learner.solve()
print(learner.predict(array("d", [5, 6])))
learner.save("learner.ridge")
```

Any contiguous `float64` buffer works, NumPy arrays included, and none is
copied unless it is read-only. The library releases the interpreter while it
works. Each call costs a few microseconds of Python, so pass many rows at a
time: on an Apple laptop, updates of 16 rows took 0.4% of their CPU time in
Python with 384 features, but 13% with 64 features.

## Checkpoints

A checkpoint is one file in the same format for every caller, with a SHA-256
digest that detects damage. Saving writes a new file and then renames it, so
an interruption leaves either the old checkpoint or the new one. The digest
does not show who wrote the file: load only files you trust.

## Learning in parts

To train on several processors, start one learner per part from the same
penalty, call `share` with the number of parts, teach each its own rows and
`merge` them. The prior is then counted once. The result equals one learner
taught all the rows, apart from rounding.
[Elisa Distributed](https://github.com/torarinvik/elisa-distributed) does this
across processes.
