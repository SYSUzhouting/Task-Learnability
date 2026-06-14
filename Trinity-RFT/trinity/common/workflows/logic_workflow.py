# -*- coding: utf-8 -*-
"""Workflow for logic reasoning tasks."""

from typing import List

from trinity.common.workflows.workflow import SimpleWorkflow, Task
from trinity.common.rewards.logic_reward import (
    ArcagiRewardFn,
    GraphPuzzleRewardFn,
    OrderingPuzzleRewardFn,
)


class LogicWorkflow(SimpleWorkflow):
    """
    Workflow for logic reasoning tasks.
    Dynamically selects the appropriate RewardFn based on the task description prefix.
    """

    def reset(self, task: Task):
        chosen_reward_fn = GraphPuzzleRewardFn  # Default fallback
        task_description = task.task_desc or ""

        if task_description.startswith("You are a world-class puzzle solver"):
            chosen_reward_fn = ArcagiRewardFn
        elif task_description.startswith("Solve the following puzzle"):
            chosen_reward_fn = OrderingPuzzleRewardFn
        elif task_description.startswith("Given the following list of predicates"):
            chosen_reward_fn = GraphPuzzleRewardFn
        else:
            self.logger.warning(
                f"No specific logic reward function matched for task. "
                f"Falling back to default: {chosen_reward_fn.__name__}"
            )

        task.reward_fn = chosen_reward_fn

        if task.format_args.system_prompt is None:
            task.format_args.system_prompt = "Please follow the following instructions."

        super().reset(task)

    def run(self) -> List:
        from trinity.common.experience import Experience

        messages = self.format_messages()

        self.logger.debug("LogicWorkflow: start chat")
        responses = self.model.chat(messages, **self.rollout_args)

        for i, response in enumerate(responses):
            reward_dict = self.reward_fn(
                response=response.response_text,
                truth=self.truth,
            )

            if response.metrics is None:
                response.metrics = {}
            response.metrics.update(reward_dict)
            reward = sum(reward_dict.values())
            response.reward = reward
            response.eid.run = i + self.run_id_base

            self.logger.debug(
                f"task_desc: {self.task_desc} | "
                f"response: {response.response_text} | "
                f"truth: {self.truth} | "
                f"reward_dict: {reward_dict} | "
                f"total_reward: {reward}"
            )

        return responses
