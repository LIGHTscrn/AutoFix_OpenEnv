"""
Comprehensive tests for AutoFix OpenEnv
Tests all 3 tasks, the environment API, graders, and reward function.
"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from autofix_env import (
    AutoFixEnvironment,
    Action, ActionType,
    Observation, ObservationType,
    Reward,
    EnvironmentState,
    TASK_GRADERS,
    get_grader,
    grade_task
)


class TestModels:
    """Test Pydantic models."""
    
    def test_action_creation(self):
        """Test creating an Action."""
        action = Action(
            action_type=ActionType.NAVIGATE,
            target="complaint",
            text=None,
            parameters={},
            metadata={}
        )
        assert action.action_type == ActionType.NAVIGATE
        assert action.target == "complaint"
    
    def test_action_enum(self):
        """Test ActionType enum values."""
        assert ActionType.NAVIGATE.value == "navigate"
        assert ActionType.CLICK.value == "click"
        assert ActionType.SUBMIT.value == "submit"
    
    def test_observation_creation(self):
        """Test creating an Observation."""
        obs = Observation(
            observation_type=ObservationType.PAGE_CONTENT,
            content="Test content",
            available_actions=[ActionType.NAVIGATE, ActionType.CLICK],
            page_title="Test Page"
        )
        assert obs.observation_type == ObservationType.PAGE_CONTENT
        assert obs.content == "Test content"
        assert len(obs.available_actions) == 2
    
    def test_reward_creation(self):
        """Test creating a Reward."""
        reward = Reward(
            score=0.5,
            feedback="Good action",
            partial_progress=0.3
        )
        assert reward.score == 0.5
        assert reward.feedback == "Good action"
        assert reward.partial_progress == 0.3
    
    def test_reward_bounds(self):
        """Test reward score bounds."""
        with pytest.raises(Exception):
            Reward(score=2.0, feedback="Too high")
        
        with pytest.raises(Exception):
            Reward(score=-2.0, feedback="Too low")


class TestEnvironment:
    """Test environment functionality."""
    
    def test_environment_initialization(self):
        """Test environment initialization."""
        env = AutoFixEnvironment(task_id="file_internet_complaint")
        assert env is not None
        assert env._task_id == "file_internet_complaint"
    
    def test_reset_returns_observation(self):
        """Test reset returns an Observation."""
        env = AutoFixEnvironment(task_id="file_internet_complaint")
        obs = env.reset()
        assert isinstance(obs, Observation)
        assert obs.content is not None
        assert len(obs.available_actions) > 0
    
    def test_step_returns_tuple(self):
        """Test step returns (observation, reward, done, info)."""
        env = AutoFixEnvironment(task_id="file_internet_complaint")
        env.reset()
        
        action = Action(action_type=ActionType.READ, target="page")
        result = env.step(action)
        
        assert len(result) == 4
        obs, reward, done, info = result
        assert isinstance(obs, Observation)
        assert isinstance(reward, Reward)
        assert isinstance(done, bool)
        assert isinstance(info, dict)
    
    def test_step_updates_state(self):
        """Test step updates environment state."""
        env = AutoFixEnvironment(task_id="file_internet_complaint")
        env.reset()
        
        action = Action(action_type=ActionType.READ, target="page")
        env.step(action)
        
        state = env.state()
        assert state.step_count == 1
        assert len(state.action_history) == 1
    
    def test_state_returns_environment_state(self):
        """Test state returns EnvironmentState."""
        env = AutoFixEnvironment(task_id="file_internet_complaint")
        env.reset()
        
        state = env.state()
        assert isinstance(state, EnvironmentState)
        assert state.current_task == "file_internet_complaint"
    
    def test_episode_done_after_max_steps(self):
        """Test episode ends after max steps."""
        env = AutoFixEnvironment(task_id="file_internet_complaint")
        env.reset()
        
        done = False
        steps = 0
        max_steps = 100  # More than task's max
        
        while not done and steps < max_steps:
            action = Action(action_type=ActionType.READ, target="page")
            obs, reward, done, info = env.step(action)
            steps += 1
        
        # Should be done eventually
        assert steps <= env._max_steps + 1
    
    def test_different_tasks(self):
        """Test all 3 tasks can be initialized."""
        tasks = [
            "file_internet_complaint",
            "compare_service_prices",
            "cancel_subscription"
        ]
        
        for task_id in tasks:
            env = AutoFixEnvironment(task_id=task_id)
            obs = env.reset()
            assert isinstance(obs, Observation)
            assert env._task_id == task_id


class TestTask1Easy:
    """Test Task 1: File Internet Complaint (Easy)."""
    
    def test_optimal_trajectory(self):
        """Test an optimal trajectory for task 1."""
        env = AutoFixEnvironment(task_id="file_internet_complaint")
        obs = env.reset()
        
        # Step 1: Navigate to complaint page
        action = Action(action_type=ActionType.NAVIGATE, target="complaint")
        obs, reward, done, info = env.step(action)
        assert obs.page_title == "File a Complaint"
        assert reward.partial_progress > 0
        
        # Step 2: Select internet speed category
        action = Action(action_type=ActionType.CLICK, target="category_internet_speed")
        obs, reward, done, info = env.step(action)
        assert "selected_internet_category" in env._state.completed_actions
        
        # Step 3: Fill form with details
        action = Action(
            action_type=ActionType.FILL_FORM,
            metadata={
                "details": "My internet speed is consistently 5 Mbps instead of the promised 50 Mbps. This has been ongoing for 2 weeks."
            }
        )
        obs, reward, done, info = env.step(action)
        assert reward.partial_progress > 0
        
        # Step 4: Submit complaint
        action = Action(action_type=ActionType.SUBMIT, target="submit_complaint")
        obs, reward, done, info = env.step(action)
        
        # Should be done and on confirmation page
        assert done
        assert env._state.current_page == "complaint_confirmation"
        assert info["final_score"] >= 0.7
    
    def test_partial_completion(self):
        """Test partial completion gets partial score."""
        env = AutoFixEnvironment(task_id="file_internet_complaint")
        obs = env.reset()
        
        # Only navigate to complaint page
        action = Action(action_type=ActionType.NAVIGATE, target="complaint")
        obs, reward, done, info = env.step(action)
        
        # Force end episode
        env._episode_done = True
        
        # Grade should give partial score
        score = grade_task(
            "file_internet_complaint",
            env._action_history,
            env._state.model_dump()
        )
        assert 0.0 < score < 1.0


class TestTask2Medium:
    """Test Task 2: Compare Service Prices (Medium)."""
    
    def test_optimal_trajectory(self):
        """Test an optimal trajectory for task 2."""
        env = AutoFixEnvironment(task_id="compare_service_prices")
        obs = env.reset()
        
        # Step 1: Navigate to comparison page
        action = Action(action_type=ActionType.NAVIGATE, target="compare")
        obs, reward, done, info = env.step(action)
        assert env._state.current_page == "compare"
        
        # Step 2-4: Research multiple providers
        providers = ["provider_fastnet", "provider_speedconnect", "provider_valuenet"]
        for provider in providers:
            action = Action(action_type=ActionType.CLICK, target=provider)
            obs, reward, done, info = env.step(action)
        
        # Step 5: Compare providers
        action = Action(action_type=ActionType.COMPARE, target="selected_providers")
        obs, reward, done, info = env.step(action)
        
        # Step 6: Make decision
        action = Action(action_type=ActionType.DECIDE, text="ValueNet offers the best value")
        obs, reward, done, info = env.step(action)
        
        # Should be done
        assert done
        assert info["final_score"] >= 0.7


class TestTask3Hard:
    """Test Task 3: Cancel Subscription (Hard)."""
    
    def test_optimal_trajectory(self):
        """Test an optimal trajectory for task 3."""
        env = AutoFixEnvironment(task_id="cancel_subscription")
        obs = env.reset()
        
        # Step 1: Navigate to subscriptions
        action = Action(action_type=ActionType.NAVIGATE, target="subscriptions")
        obs, reward, done, info = env.step(action)
        assert env._state.current_page == "subscriptions"
        
        # Step 2: Click on subscription
        action = Action(action_type=ActionType.CLICK, target="sub_streamflix")
        obs, reward, done, info = env.step(action)
        assert env._state.current_page == "subscription_details"
        
        # Step 3: Initiate cancellation
        action = Action(action_type=ActionType.CANCEL_SUBSCRIPTION, target="cancel_subscription")
        obs, reward, done, info = env.step(action)
        assert env._state.current_page == "cancellation_retention"
        
        # Step 4: Decline retention offer
        action = Action(action_type=ActionType.CLICK, target="continue_cancel")
        obs, reward, done, info = env.step(action)
        assert env._state.current_page == "cancellation_confirm"
        
        # Step 5: Confirm cancellation
        action = Action(action_type=ActionType.CONFIRM, target="yes_cancel")
        obs, reward, done, info = env.step(action)
        
        # Should be done
        assert done
        assert env._state.current_page == "cancellation_complete"
        assert info["final_score"] >= 0.65


class TestGraders:
    """Test task graders."""
    
    def test_all_tasks_have_graders(self):
        """Test all 3 tasks have graders."""
        assert len(TASK_GRADERS) == 3
        assert "file_internet_complaint" in TASK_GRADERS
        assert "compare_service_prices" in TASK_GRADERS
        assert "cancel_subscription" in TASK_GRADERS
    
    def test_grader_returns_float(self):
        """Test grader returns float between 0.0 and 1.0."""
        grader = get_grader("file_internet_complaint")
        score = grader.grade([], {})
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
    
    def test_get_grader_valid(self):
        """Test get_grader returns correct grader."""
        for task_id in TASK_GRADERS.keys():
            grader = get_grader(task_id)
            assert grader.task_id == task_id
    
    def test_get_grader_invalid(self):
        """Test get_grader raises error for invalid task."""
        with pytest.raises(ValueError):
            get_grader("invalid_task")
    
    def test_grade_task_function(self):
        """Test grade_task helper function."""
        score = grade_task("file_internet_complaint", [], {})
        assert 0.0 <= score <= 1.0


class TestRewardFunction:
    """Test reward function."""
    
    def test_positive_reward_for_correct_action(self):
        """Test correct actions get positive rewards."""
        env = AutoFixEnvironment(task_id="file_internet_complaint")
        env.reset()
        
        # Navigate to complaint
        action = Action(action_type=ActionType.NAVIGATE, target="complaint")
        obs, reward, done, info = env.step(action)
        
        # Should have positive partial progress
        assert reward.partial_progress > 0
    
    def test_negative_reward_for_invalid_action(self):
        """Test invalid actions get negative rewards."""
        env = AutoFixEnvironment(task_id="file_internet_complaint")
        env.reset()
        
        # Navigate to invalid page
        action = Action(action_type=ActionType.NAVIGATE, target="nonexistent_page")
        obs, reward, done, info = env.step(action)
        
        # Should have negative reward
        assert reward.score < 0
        assert reward.penalty_reason is not None
    
    def test_partial_progress_accumulates(self):
        """Test partial progress accumulates over steps."""
        env = AutoFixEnvironment(task_id="file_internet_complaint")
        env.reset()
        
        # Navigate to complaint
        action = Action(action_type=ActionType.NAVIGATE, target="complaint")
        obs, reward1, done, info = env.step(action)
        
        # Select category
        action = Action(action_type=ActionType.CLICK, target="category_internet_speed")
        obs, reward2, done, info = env.step(action)
        
        # Both should have partial progress
        assert reward1.partial_progress > 0
        assert reward2.partial_progress > 0


class TestBaselineInference:
    """Test baseline inference script."""
    
    def test_mock_baseline_runs(self):
        """Test mock baseline inference runs without errors."""
        import subprocess
        result = subprocess.run(
            ["python", "baseline_inference.py", "--mock"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent
        )
        
        # Should complete successfully
        assert result.returncode == 0
        assert "Average score" in result.stdout


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
