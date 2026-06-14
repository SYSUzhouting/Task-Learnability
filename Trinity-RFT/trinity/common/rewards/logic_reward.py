# -*- coding: utf-8 -*-
"""Reward functions for logic reasoning tasks."""
import re
from typing import Any, List, Optional
import ast

import numpy as np

from trinity.common.rewards.reward_fn import RewardFn


# ==============================================================================
#  ARC-AGI Grid Puzzle Reward Function
# ==============================================================================

class ArcagiRewardFn(RewardFn):
    """
    Reward function for ARC-AGI grid puzzles.
    Extracts grid from <answer> tags, handles size mismatches via padding,
    and performs binary (all-or-nothing) comparison.
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.pad_value = -1

    def _parse_grid(self, grid_str: str) -> Optional[List[List[int]]]:
        if not isinstance(grid_str, str):
            if isinstance(grid_str, list):
                return grid_str
            return None

        cleaned_str = grid_str.replace('\n', '').strip()
        if not cleaned_str:
            return None

        try:
            parsed_obj = ast.literal_eval(cleaned_str)
            if isinstance(parsed_obj, list) and all(isinstance(row, list) for row in parsed_obj):
                return [[int(el) for el in row] for row in parsed_obj]
            return None
        except (ValueError, SyntaxError, TypeError, MemoryError):
            return None

    def _extract_solution(self, response: str) -> Optional[List[List[int]]]:
        answer_pattern = r'<answer>(.*?)</answer>'
        matches = list(re.finditer(answer_pattern, response, flags=re.DOTALL))
        if not matches:
            return None
        final_answer_str = matches[-1].group(1)
        return self._parse_grid(final_answer_str)

    def _compare_solutions(
        self, gen_grid: List[List[int]], truth_grid: List[List[int]]
    ) -> float:
        if not gen_grid or not truth_grid:
            return 0.0

        try:
            if any(not row for row in gen_grid) or any(not row for row in truth_grid):
                if gen_grid == truth_grid:
                    return 1.0
                return 0.0

            max_rows = max(len(gen_grid), len(truth_grid))
            max_cols_gen = max(len(row) for row in gen_grid) if gen_grid and any(gen_grid) else 0
            max_cols_truth = max(len(row) for row in truth_grid) if truth_grid and any(truth_grid) else 0
            max_cols = max(max_cols_gen, max_cols_truth)

            if max_rows == 0 or max_cols == 0:
                return 1.0 if not gen_grid and not truth_grid else 0.0

            target_shape = (max_rows, max_cols)

            padded_gen = np.full(target_shape, self.pad_value, dtype=int)
            for r, row_data in enumerate(gen_grid):
                padded_gen[r, :len(row_data)] = row_data

            padded_truth = np.full(target_shape, self.pad_value, dtype=int)
            for r, row_data in enumerate(truth_grid):
                padded_truth[r, :len(row_data)] = row_data

            is_correct = np.array_equal(padded_gen, padded_truth)
            return 1.0 if is_correct else 0.0
        except (TypeError, ValueError):
            return 0.0

    def __call__(self, response: str, truth: Any, **kwargs) -> dict[str, float]:
        predicted_grid = self._extract_solution(response)
        truth_grid = self._parse_grid(truth)

        if predicted_grid is None or truth_grid is None:
            return {"accuracy": 0.0}

        score = self._compare_solutions(predicted_grid, truth_grid)
        return {"accuracy": score}


# ==============================================================================
#  Ordering Puzzle Reward Function
# ==============================================================================

class OrderingPuzzleRewardFn(RewardFn):
    """
    Reward function for ordering puzzles.
    Extracts a list from <answer> tags and performs exact order-sensitive comparison.
    Score is 1.0 if identical, 0.0 otherwise.
    """

    def __init__(self, **kwargs):
        super().__init__()

    def _extract_solution(self, solution_str: str) -> Optional[list]:
        answer_pattern = r'<answer>(.*?)</answer>'
        matches = list(re.finditer(answer_pattern, solution_str, flags=re.DOTALL))
        if not matches:
            return None

        final_answer = matches[-1].group(1).strip()
        try:
            parsed_list = ast.literal_eval(final_answer)
            if isinstance(parsed_list, list):
                return [str(item).lower().strip() for item in parsed_list]
            return None
        except (ValueError, SyntaxError, MemoryError, TypeError):
            return None

    def __call__(self, response: str, truth: Any, **kwargs) -> dict[str, float]:
        predicted_list = self._extract_solution(response)
        if predicted_list is None:
            return {"accuracy": 0.0}

        truth_list = None
        if isinstance(truth, str):
            try:
                parsed_truth = ast.literal_eval(truth)
                if isinstance(parsed_truth, list):
                    truth = parsed_truth
            except (ValueError, SyntaxError):
                return {"accuracy": 0.0}

        if isinstance(truth, (list, np.ndarray)):
            if isinstance(truth, np.ndarray):
                truth = truth.tolist()
            truth_list = [str(item).lower().strip() for item in truth]

        if truth_list is None:
            return {"accuracy": 0.0}

        score = 1.0 if predicted_list == truth_list else 0.0
        return {"accuracy": score}


# ==============================================================================
#  Graph/Deduction Puzzle Reward Function
# ==============================================================================

class GraphPuzzleRewardFn(RewardFn):
    """
    Reward function for logic deduction puzzles with single string answer.
    Extracts answer from <answer> tags, standardizes (strip + lowercase),
    and performs binary string comparison.
    """

    ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

    def __init__(self, **kwargs):
        super().__init__()

    def __call__(self, response: str, truth: Any, **kwargs) -> dict[str, float]:
        match = self.ANSWER_PATTERN.search(response)
        if not match:
            return {"accuracy": 0.0}

        predicted_str = match.group(1)
        standardized_prediction = predicted_str.strip().lower()

        parsed_truth = truth
        if isinstance(truth, str):
            try:
                parsed_truth = ast.literal_eval(truth)
            except (ValueError, SyntaxError):
                pass

        standardized_truth = str(parsed_truth).strip().lower()

        score = 1.0 if standardized_prediction == standardized_truth else 0.0
        return {"accuracy": score}
