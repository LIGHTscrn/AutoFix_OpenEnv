"""
AutoFix OpenEnv - An AI-powered autonomous agent environment for solving real-world friction tasks.

This package implements the full OpenEnv interface for simulating real-world tasks like:
- Filing complaints with service providers
- Comparing prices and services  
- Managing subscriptions

Usage:
    from autofix_env import AutoFixEnvironment
    
    env = AutoFixEnvironment(task_id="file_internet_complaint")
    obs = env.reset()
    while True:
        action = create_action(obs)  # Your agent logic
        obs, reward, done, info = env.step(action)
        if done:
            break
"""

from .models import (
    Action, ActionType,
    Observation, ObservationType,
    Reward,
    TaskConfig,
    EnvironmentState
)
from .environment import AutoFixEnvironment
from .tasks import TASK_GRADERS, get_grader, grade_task

__version__ = "0.1.0"
__all__ = [
    "AutoFixEnvironment",
    "Action",
    "ActionType",
    "Observation",
    "ObservationType",
    "Reward",
    "TaskConfig",
    "EnvironmentState",
    "TASK_GRADERS",
    "get_grader",
    "grade_task",
]
