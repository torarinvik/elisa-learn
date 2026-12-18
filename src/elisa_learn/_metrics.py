"""Targets for classification and measures of how well rates match them."""
from itertools import groupby
from math import log
from operator import index


def _rows(values, name):
    """A matrix of rates as a list of rows, taking the last step of a (steps, batch, width) view."""
    rows = values.tolist() if isinstance(values, memoryview) else [list(row) for row in values]
    if rows and rows[0] and isinstance(rows[0][0], list):
        rows = rows[-1]
    if not rows:
        raise ValueError(f"{name} must hold at least one row")
    return rows


def one_hot(labels, classes):
    """One row per label with 1 at the label's class and 0 elsewhere."""
    classes = index(classes)
    if classes < 1:
        raise ValueError("classes must be positive")
    rows = []
    for position, label in enumerate(labels):
        label = index(label)
        if not 0 <= label < classes:
            raise ValueError(f"labels[{position}] is {label}, outside 0 to {classes - 1}")
        rows.append([1.0 if column == label else 0.0 for column in range(classes)])
    return rows


def predicted_labels(rates):
    """Each row's class: the column with the largest rate, the first of equal ones.

    Takes the same shapes as `accuracy`.
    """
    return [max(range(len(row)), key=row.__getitem__) for row in _rows(rates, "rates")]


def accuracy(rates, labels):
    """The fraction of rows whose largest rate is at the row's label.

    rates is a (batch, classes) matrix, or a (steps, batch, classes) view
    such as `predict` returns, whose last step is used.
    """
    rows = _rows(rates, "rates")
    predicted, labels = _predicted(rows, labels)
    return sum(guess == label for guess, label in zip(predicted, labels)) / len(rows)


def top_k_accuracy(rates, labels, k):
    """The fraction of rows whose label is among the row's `k` largest rates.

    Takes the same shapes as `accuracy`, which is top_k_accuracy with k=1.
    Equal rates rank in class order.
    """
    rows = _rows(rates, "rates")
    k = index(k)
    if not 1 <= k <= len(rows[0]):
        raise ValueError(f"k must lie between 1 and the {len(rows[0])} classes")
    labels = [index(label) for label in labels]
    if len(labels) != len(rows):
        raise ValueError(f"expected {len(rows)} labels, received {len(labels)}")
    ranked = (sorted(range(len(row)), key=lambda column: -row[column])[:k] for row in rows)
    return sum(label in best for best, label in zip(ranked, labels)) / len(rows)


def _predicted(rows, labels):
    """Each row's class with the largest rate, beside the labels as integers."""
    labels = [index(label) for label in labels]
    if len(labels) != len(rows):
        raise ValueError(f"expected {len(rows)} labels, received {len(labels)}")
    return [max(range(len(row)), key=row.__getitem__) for row in rows], labels


def confusion_matrix(rates, labels):
    """Counts of each label against each predicted class, as rows by label and columns by prediction.

    Takes the same shapes as `accuracy`; the prediction is the class with
    the largest rate.
    """
    rows = _rows(rates, "rates")
    predicted, labels = _predicted(rows, labels)
    classes = len(rows[0])
    counts = [[0] * classes for _ in range(classes)]
    for position, (label, guess) in enumerate(zip(labels, predicted)):
        if not 0 <= label < classes:
            raise ValueError(f"labels[{position}] is {label}, outside 0 to {classes - 1}")
        counts[label][guess] += 1
    return counts


def class_scores(matrix):
    """Each class's precision, recall, F1 score and support from a `confusion_matrix`.

    Precision is the share of predictions of the class that were right,
    recall the share of the class's samples predicted as it, and support
    how many samples carry the class. A share of nothing counts as 0.
    """
    rows = [[index(count) for count in row] for row in matrix]
    if not rows or any(len(row) != len(rows) for row in rows):
        raise ValueError("matrix must be a square confusion matrix with at least one class")
    scores = []
    for label, row in enumerate(rows):
        hits, predicted, support = row[label], sum(other[label] for other in rows), sum(row)
        precision = hits / predicted if predicted else 0.0
        recall = hits / support if support else 0.0
        both = precision + recall
        scores.append({"precision": precision, "recall": recall,
                       "f1": 2 * precision * recall / both if both else 0.0, "support": support})
    return scores


def cross_entropy(rates, labels, *, floor=1e-12):
    """The mean negative log of the rate each row gives its label, for softmax outputs.

    Takes the same shapes as `accuracy`. Rates below floor count as floor,
    so a confident mistake costs a large but finite amount.
    """
    rows = _rows(rates, "rates")
    labels = [index(label) for label in labels]
    if len(labels) != len(rows):
        raise ValueError(f"expected {len(rows)} labels, received {len(labels)}")
    return -sum(log(max(row[label], floor)) for row, label in zip(rows, labels)) / len(rows)


def balanced_accuracy(rates, labels):
    """The mean over the classes among the labels of the share of each class's rows predicted as it.

    Takes the same shapes as `accuracy`. Every class that occurs counts the
    same however many rows carry it, so always guessing a common class
    scores no better than chance.
    """
    scores = class_scores(confusion_matrix(rates, labels))
    recalls = [score["recall"] for score in scores if score["support"]]
    return sum(recalls) / len(recalls)


def _area(scored):
    """The share of (inside, outside) pairs of (score, inside) entries where inside scores higher, ties half."""
    inside = sum(member for _, member in scored)
    outside = len(scored) - inside
    rank_sum, first = 0.0, 1
    for _, group in groupby(sorted(scored), key=lambda entry: entry[0]):
        members = [member for _, member in group]
        # Equal scores share the mean of the ranks they span.
        rank_sum += sum(members) * (first + (len(members) - 1) / 2)
        first += len(members)
    return (rank_sum - inside * (inside + 1) / 2) / (inside * outside)


def roc_auc(rates, labels):
    """The area under the ROC curve: the chance a row of a class outranks a row outside it.

    Takes the same shapes as `accuracy`. With two classes it is the area of
    column 1 for label 1; with more, the mean of each class's area against
    the rest, over the classes with rows both in and outside them. Equal
    rates count half.
    """
    rows = _rows(rates, "rates")
    labels = [index(label) for label in labels]
    if len(labels) != len(rows):
        raise ValueError(f"expected {len(rows)} labels, received {len(labels)}")
    classes = len(rows[0])
    if classes < 2:
        raise ValueError("roc_auc needs at least two classes")
    for position, label in enumerate(labels):
        if not 0 <= label < classes:
            raise ValueError(f"labels[{position}] is {label}, outside 0 to {classes - 1}")
    columns = (1,) if classes == 2 else range(classes)
    areas = [_area([(row[column], int(label == column)) for row, label in zip(rows, labels)])
             for column in columns if 0 < labels.count(column) < len(labels)]
    if not areas:
        raise ValueError("roc_auc needs rows both inside and outside a class")
    return sum(areas) / len(areas)
