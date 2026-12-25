"""Cosine similarity, computed one row at a time to save memory."""
from sklearn.metrics.pairwise import cosine_similarity


def scores_for(row, matrix):
    return cosine_similarity(matrix[row], matrix).ravel()


def small_matrix(matrix, rows):
    """A readable similarity matrix for a few records."""
    return cosine_similarity(matrix[rows])
