"""
Distance metrics computation for F-matrix analysis.

Provides various distance metrics including:
- Nei's genetic distance
- F-based distances (1-F, 1/F, etc.)
"""

import numpy as np


def compute_nei_distance(F_matrix):
    """
    Compute Nei's standard genetic distance from F-matrix.

    Nei's standard genetic distance (1972):
        D_ij = -ln(F_ij / sqrt(F_ii * F_jj))

    where F_ij is the probability of identity by descent.

    Args:
        F_matrix: (M, M) F-matrix (IBD probability matrix)

    Returns:
        distance_matrix: (M, M) Nei's genetic distance

    References:
        Nei, M. (1972). Genetic distance between populations.
        The American Naturalist, 106(949), 283-292.
    """
    M = F_matrix.shape[0]
    distance = np.zeros((M, M))

    for i in range(M):
        for j in range(M):
            if i == j:
                distance[i, j] = 0.0  # Self-distance is 0
            else:
                # Nei's formula: D = -ln(J_xy / sqrt(J_x * J_y))
                J_ij = F_matrix[i, j]
                J_ii = F_matrix[i, i]
                J_jj = F_matrix[j, j]

                numerator = J_ij
                denominator = np.sqrt(J_ii * J_jj)

                distance[i, j] = -np.log(numerator / denominator)

    return distance


def compute_gst_distance(F_matrix):
    """
    Compute G_ST (Nei's standardized genetic distance) from F-matrix.

    G_ST is a standardized measure of genetic differentiation that accounts
    for within-population diversity. It ranges from 0 (no differentiation)
    to 1 (complete differentiation).

    Formula for populations X and Y:
        G_ST = (J_S - J_T) / (1 - J_T)

    where:
        J_T = (J_XX + 2*J_XY + J_YY) / 4  (total heterozygosity)
        J_S = (J_XX + J_YY) / 2           (subpopulation heterozygosity)

    This simplifies to:
        G_ST(i,j) = (F_ii + F_jj - 2*F_ij) / (4 - F_ii - 2*F_ij - F_jj)

    Args:
        F_matrix: (M, M) F-matrix (IBD probability matrix)

    Returns:
        distance_matrix: (M, M) G_ST distance matrix

    Notes:
        - Diagonal elements are set to 0 (no distance within same population)
        - If denominator is close to 0 (< 1e-10), returns np.nan
        - Can produce negative values if F_ij > (F_ii + F_jj)/2
          (indicates higher between-population IBD than within-population)

    References:
        Nei, M. (1973). Analysis of gene diversity in subdivided populations.
        Proceedings of the National Academy of Sciences, 70(12), 3321-3323.
    """
    M = F_matrix.shape[0]
    distance = np.zeros((M, M))

    for i in range(M):
        for j in range(M):
            if i == j:
                distance[i, j] = 0.0  # Self-distance is 0
            else:
                F_ii = F_matrix[i, i]
                F_jj = F_matrix[j, j]
                F_ij = F_matrix[i, j]

                numerator = F_ii + F_jj - 2 * F_ij
                denominator = 4 - F_ii - 2 * F_ij - F_jj

                # Handle edge cases where denominator is close to 0
                if abs(denominator) < 1e-10:
                    # This occurs when F_ii + 2*F_ij + F_jj ≈ 4
                    # which is theoretically possible if all F values are very high
                    distance[i, j] = np.nan
                else:
                    distance[i, j] = numerator / denominator

    return distance


def compute_f_distance(F_matrix, method='1-F'):
    """
    Compute distance from F-matrix using various methods.

    Args:
        F_matrix: (M, M) F-matrix (IBD probability matrix)
        method: Distance metric to use
            '1-F': Simple complement (1 - F_ij)
                   Interprets F as similarity, distance = dissimilarity
            'nei': Nei's genetic distance
                   Standard population genetics metric
            'gst': Nei's G_ST (standardized genetic distance)
                   Accounts for within-population diversity
            'sqrt': sqrt(1 - F_ij)
                   Sometimes used in population genetics
            '-log': -log(F_ij)
                   Additive distance metric

    Returns:
        distance_matrix: (M, M) distance matrix

    Examples:
        >>> F = np.array([[1.0, 0.9, 0.7],
        ...               [0.9, 1.0, 0.8],
        ...               [0.7, 0.8, 1.0]])
        >>> d = compute_f_distance(F, method='1-F')
        >>> d[0, 1]  # Distance between agent 0 and 1
        0.1
    """
    if method == '1-F':
        # Simple complement: higher F → lower distance
        distance = 1.0 - F_matrix
        # Ensure diagonal is 0
        np.fill_diagonal(distance, 0.0)
        return distance

    elif method == 'nei':
        return compute_nei_distance(F_matrix)

    elif method == 'gst':
        return compute_gst_distance(F_matrix)

    elif method == 'sqrt':
        # Square root of dissimilarity
        distance = np.sqrt(1.0 - F_matrix)
        np.fill_diagonal(distance, 0.0)
        return distance

    elif method == '-log':
        # Additive metric: -log(F)
        distance = -np.log(F_matrix)
        np.fill_diagonal(distance, 0.0)
        return distance

    else:
        raise ValueError(f"Unknown method: {method}. "
                        f"Choose from: '1-F', 'nei', 'gst', 'sqrt', '-log'")


def compare_distance_methods(F_matrix, methods=None):
    """
    Compare multiple distance methods on the same F-matrix.

    Args:
        F_matrix: (M, M) F-matrix
        methods: List of method names, or None for all methods

    Returns:
        dict: {method_name: distance_matrix}
    """
    if methods is None:
        methods = ['1-F', 'nei', 'gst', 'sqrt', '-log']

    results = {}
    for method in methods:
        results[method] = compute_f_distance(F_matrix, method=method)

    return results
