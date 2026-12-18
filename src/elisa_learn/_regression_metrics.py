"""Measures of how far predicted values lie from real-valued targets."""


def _nested(values):
    """Numbers as nested lists of floats, reading a memoryview through `tolist`."""
    if isinstance(values, memoryview):
        return _nested(values.tolist())
    if isinstance(values, (int, float)):
        return float(values)
    return [_nested(item) for item in values]


def _depth(values):
    """How many list levels wrap the numbers: 1 for a row, 2 for a matrix, 3 for a sequence."""
    depth = 0
    while isinstance(values, list):
        if not values:
            raise ValueError("values must not hold an empty list")
        values, depth = values[0], depth + 1
    return depth


def _matrix(values, depth):
    """Rows of a value list: a row is one column, and a sequence's frames stack their rows."""
    if depth == 1:
        return [[value] for value in values]
    if depth == 2:
        return values
    return [row for frame in values for row in frame]


def _paired_rows(predictions, targets):
    """Predicted and target rows of one width, as the regression measures compare them.

    A (steps, batch, width) prediction against a (batch, width) target uses
    its last step, as `predict` output meets a sample's target. Two
    sequences compare frame by frame.
    """
    predicted, expected = _nested(predictions), _nested(targets)
    if not isinstance(predicted, list) or not isinstance(expected, list):
        raise ValueError("predictions and targets must be rows, matrices or sequences")
    predicted_depth, expected_depth = _depth(predicted), _depth(expected)
    if predicted_depth == 3 and expected_depth == 2:
        predicted, predicted_depth = predicted[-1], 2
    if predicted_depth > 3 or expected_depth > 3:
        raise ValueError("predictions and targets must have at most three dimensions")
    predicted_rows, expected_rows = _matrix(predicted, predicted_depth), _matrix(expected, expected_depth)
    if len(predicted_rows) != len(expected_rows):
        raise ValueError(f"expected {len(predicted_rows)} target rows, received {len(expected_rows)}")
    width = len(predicted_rows[0])
    if any(len(row) != width for row in predicted_rows + expected_rows):
        raise ValueError(f"every prediction and target row must hold {width} values")
    return predicted_rows, expected_rows


def mean_squared_error(predictions, targets):
    """The mean of the squared differences over every value.

    predictions and targets are matrices of one row per sample. A
    (steps, batch, width) view such as `predict` returns meets a
    (batch, width) target at its last step, and a sequence of the same
    shape frame by frame. A flat list counts as one value per row.
    """
    predicted, expected = _paired_rows(predictions, targets)
    differences = [guess - truth for guess_row, truth_row in zip(predicted, expected)
                   for guess, truth in zip(guess_row, truth_row)]
    return sum(difference * difference for difference in differences) / len(differences)


def mean_absolute_error(predictions, targets):
    """The mean of the absolute differences over every value, for the shapes `mean_squared_error` takes."""
    predicted, expected = _paired_rows(predictions, targets)
    differences = [abs(guess - truth) for guess_row, truth_row in zip(predicted, expected)
                   for guess, truth in zip(guess_row, truth_row)]
    return sum(differences) / len(differences)


def _column_r2(guesses, truths):
    """One output's coefficient of determination; a constant target scores 1 when matched and 0 otherwise."""
    mean_truth = sum(truths) / len(truths)
    residual = sum((truth - guess) ** 2 for guess, truth in zip(guesses, truths))
    spread = sum((truth - mean_truth) ** 2 for truth in truths)
    if spread == 0.0:
        return 1.0 if residual == 0.0 else 0.0
    return 1.0 - residual / spread


def r2_score(predictions, targets):
    """The coefficient of determination, averaged over the outputs with equal weight.

    Each output scores 1 minus its squared error over its targets' spread
    around their mean: 1 is a perfect fit, 0 matches always predicting the
    mean, and worse fits go below 0. Takes the shapes `mean_squared_error`
    takes.
    """
    predicted, expected = _paired_rows(predictions, targets)
    columns = range(len(predicted[0]))
    scores = [_column_r2([row[column] for row in predicted], [row[column] for row in expected])
              for column in columns]
    return sum(scores) / len(scores)
