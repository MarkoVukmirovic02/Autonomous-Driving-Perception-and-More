import numpy as np


class Hungarian:
    def __init__(self, cost_matrix):
        if np.iscomplexobj(cost_matrix):
            raise ValueError("cost_matrix must contain real costs")

        matrix = np.array(cost_matrix, dtype=float, copy=True)

        if matrix.ndim != 2:
            raise ValueError("cost_matrix must be two-dimensional")

        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError(
                "This solver requires a square cost matrix"
            )

        if np.any(np.isnan(matrix)) or np.any(np.isneginf(matrix)):
            raise ValueError(
                "Costs must be finite or positive infinity"
            )

        self.cost_matrix = matrix

    def initialize_potentials(self):
        rows, columns = self.cost_matrix.shape

        alpha = np.zeros(rows)
        beta = np.zeros(columns)

        for i in range(rows):
            row_minimum = float("inf")

            for j in range(columns):
                if self.cost_matrix[i, j] < row_minimum:
                    row_minimum = self.cost_matrix[i, j]

            if not np.isfinite(row_minimum):
                raise ValueError(
                    f"Row {i} has no finite allowed cost"
                )

            alpha[i] = row_minimum

        return alpha, beta


    def reduced_cost_matrix(self, alpha, beta):
        R = np.full(self.cost_matrix.shape, np.inf)

        for i in range(R.shape[0]):
            for j in range(R.shape[1]):
                R[i, j] = (
                    self.cost_matrix[i, j]
                    - alpha[i]
                    - beta[j]
                )

        return R

    def initialize_matching(self):
        rows, columns = self.cost_matrix.shape

        row_to_col = np.full(rows, -1, dtype=int)
        col_to_row = np.full(columns, -1, dtype=int)

        return row_to_col, col_to_row


    def initialize_search(self, root, alpha, beta):
        rows, columns = self.cost_matrix.shape

        reached_rows = np.full(rows, False, dtype=bool)
        reached_columns = np.full(columns, False, dtype=bool)

        reached_rows[root] = True

        slack = np.full(columns, np.inf)
        predecessor_row = np.full(columns, -1, dtype=int)

        for j in range(columns):
            if np.isfinite(self.cost_matrix[root, j]):
                slack[j] = (
                    self.cost_matrix[root, j]
                    - alpha[root]
                    - beta[j]
                )
                predecessor_row[j] = root

        return (
            reached_rows,
            reached_columns,
            slack,
            predecessor_row,
        )

    def find_tight_column(
        self, slack, reached_columns, tolerance=1e-10
    ):
        for col in range(self.cost_matrix.shape[1]):
            if reached_columns[col]:
                continue

            if (
                np.isfinite(slack[col])
                and abs(slack[col]) <= tolerance
            ):
                return col

        return None

    def add_reached_row(self,row,alpha,beta,reached_rows,
    reached_columns,slack,predecessor_row,):

        reached_rows[row]=True

        for col in range(self.cost_matrix.shape[1]):
            if reached_columns[col]:
                continue

            if not np.isfinite(self.cost_matrix[row, col]):
                continue

            reduced_cost = (
                self.cost_matrix[row, col]
                - alpha[row]
                - beta[col]
            )

            if reduced_cost < slack[col]:
                slack[col] = reduced_cost
                predecessor_row[col] = row

    def update_potentials(
        self, alpha, beta,
        reached_rows, reached_columns, slack,
    ):
        smallest_slack = float("inf")

        for col in range(len(reached_columns)):
            if reached_columns[col]:
                continue

            if slack[col] < smallest_slack:
                smallest_slack = slack[col]

        if not np.isfinite(smallest_slack):
            raise ValueError(
                "No finite boundary slack; complete assignment is infeasible"
            )

        for row in range(len(reached_rows)):
            if reached_rows[row]:
                alpha[row] += smallest_slack

        for col in range(len(reached_columns)):
            if reached_columns[col]:
                beta[col] -= smallest_slack
            else:
                slack[col] -= smallest_slack

        return smallest_slack

    def augment_matching(
        self, free_column,
        predecessor_row, row_to_col, col_to_row,
    ):
        column = free_column

        while column != -1:
            row = predecessor_row[column]
            previous_column = row_to_col[row]

            row_to_col[row] = column
            col_to_row[column] = row

            column = previous_column


    def augment_from_root(self, root, alpha, beta, row_to_col, col_to_row):

        reached_rows,reached_columns,slack,predecessor_row,=self.initialize_search(root,alpha,beta)

        while True:
            col=self.find_tight_column(slack,reached_columns)
            if col is None:
                smallest_slack=self.update_potentials(alpha,beta,reached_rows,reached_columns,slack)
                continue
            reached_columns[col]=True
            if col_to_row[col]==-1:
                self.augment_matching(col,predecessor_row,row_to_col,col_to_row)
                return

            matched_row = col_to_row[col]

            self.add_reached_row(
                matched_row,
                alpha,
                beta,
                reached_rows,
                reached_columns,
                slack,
                predecessor_row,
            )

    def solve(self):
        alpha, beta = self.initialize_potentials()
        row_to_col, col_to_row = self.initialize_matching()

        for root in range(self.cost_matrix.shape[0]):
            if row_to_col[root] == -1:
                self.augment_from_root(
                    root,
                    alpha,
                    beta,
                    row_to_col,
                    col_to_row,
                )

        total_cost = sum(
            self.cost_matrix[row, col]
            for row, col in enumerate(row_to_col)
        )

        return row_to_col, col_to_row, total_cost, alpha, beta

if __name__ == "__main__":
    solver = Hungarian([
        [4, 1, 3],
        [2, 0, 5],
        [3, 2, 2],
    ])

    row_to_col, col_to_row, cost, alpha, beta = solver.solve()

    print("Row assignments:", row_to_col)
    print("Column assignments:", col_to_row)
    print("Total cost:", cost)
    print("Dual value:", alpha.sum() + beta.sum())

    n = solver.cost_matrix.shape[0]
    rows = np.arange(n)

    n = solver.cost_matrix.shape[0]
    rows = np.arange(n)

    # Complete matching with distinct columns.
    assert np.all((row_to_col >= 0) & (row_to_col < n))
    assert np.unique(row_to_col).size == n

    # Both matching representations agree.
    np.testing.assert_array_equal(
        col_to_row[row_to_col],
        rows,
    )

    # No forbidden edge was selected.
    selected_costs = solver.cost_matrix[rows, row_to_col]
    assert np.all(np.isfinite(selected_costs))

    reduced = solver.reduced_cost_matrix(alpha, beta)
    allowed = np.isfinite(solver.cost_matrix)

    # Numerical tolerance for this small example.
    tolerance = 1e-9

    # Dual feasibility.
    assert np.all(reduced[allowed] >= -tolerance)

    # Every selected edge is tight.
    np.testing.assert_allclose(
        reduced[rows, row_to_col],
        0.0,
        atol=tolerance,
        rtol=0.0,
    )

    # Original objective and primal–dual agreement.
    np.testing.assert_allclose(
        cost, selected_costs.sum(),
        atol=tolerance, rtol=0.0,
    )
    np.testing.assert_allclose(
        cost, alpha.sum() + beta.sum(),
        atol=n * tolerance, rtol=0.0,
    )

    print("Matching and optimality checks passed.")

    # 1. Negative costs are valid.
    _, _, cost, _, _ = Hungarian([
        [-3, 2],
        [1, -2],
    ]).solve()
    np.testing.assert_allclose(cost, -5.0)

    # 2. Forbidden edges must not be selected.
    assignment, _, cost, _, _ = Hungarian([
        [np.inf, 2],
        [3, np.inf],
    ]).solve()
    np.testing.assert_array_equal(assignment, [1, 0])
    np.testing.assert_allclose(cost, 5.0)

    # 3. Ties: check the objective, not a particular permutation.
    assignment, _, cost, _, _ = Hungarian([
        [1, 1],
        [1, 1],
    ]).solve()
    assert np.unique(assignment).size == 2
    np.testing.assert_allclose(cost, 2.0)

    # 4. Every row has an allowed edge, but both require column 0.
    # No complete matching exists.
    try:
        Hungarian([
            [1, np.inf],
            [2, np.inf],
        ]).solve()
    except ValueError:
        pass
    else:
        raise AssertionError("Expected an infeasibility error")

    # 5. Empty square problem.
    row_map, col_map, cost, _, _ = Hungarian(
        np.empty((0, 0))
    ).solve()
    assert row_map.size == 0
    assert col_map.size == 0
    assert cost == 0

    print("Assignment edge-case checks passed.")

    from Perception.tracking.association_costs import (
        build_augmented_cost_matrix,
    )

    pair_costs = np.array([
        [-np.log(0.9 * 0.2), np.inf, -np.log(0.9 * 0.01)],
        [np.inf, -np.log(0.8 * 0.3), -np.log(0.8 * 0.02)],
    ])

    miss_costs = -np.log(np.array([0.1, 0.2]))
    unassigned_costs = -np.log(np.array([0.01, 0.02, 0.01]))

    augmented = build_augmented_cost_matrix(
        pair_costs,
        miss_costs,
        unassigned_costs,
    )

    row_map, col_map, cost, alpha, beta = Hungarian(
        augmented
    ).solve()

    print("Augmented row assignments:", row_map)
    print("Tracking assignment cost:", cost)

    # Real track rows 0 and 1 should select detections 0 and 1.
    np.testing.assert_array_equal(row_map[:2], [0, 1])

    expected_cost = (
        pair_costs[0, 0]
        + pair_costs[1, 1]
        + unassigned_costs[2]
    )

    np.testing.assert_allclose(cost, expected_cost)
    np.testing.assert_allclose(
        cost,
        alpha.sum() + beta.sum(),
    )

    print("Augmented tracking-assignment check passed.")