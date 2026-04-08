#!/usr/bin/env python3
"""
OpenEnv Validation Script
Validates that the AutoFix environment meets the OpenEnv specification.
Run this to verify compliance before deployment.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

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


def validate_models():
    """Validate Pydantic models."""
    print("✓ Validating Pydantic models...")
    
    # Test Action model
    action = Action(
        action_type=ActionType.NAVIGATE,
        target="complaint",
        text=None,
        parameters={},
        metadata={}
    )
    assert action.action_type == ActionType.NAVIGATE
    assert action.target == "complaint"
    print("  ✓ Action model: PASS")
    
    # Test Observation model
    obs = Observation(
        observation_type=ObservationType.PAGE_CONTENT,
        content="Test content",
        available_actions=[ActionType.NAVIGATE],
        page_title="Test"
    )
    assert obs.observation_type == ObservationType.PAGE_CONTENT
    assert isinstance(obs.content, str)
    print("  ✓ Observation model: PASS")
    
    # Test Reward model
    reward = Reward(
        score=0.5,
        feedback="Good",
        partial_progress=0.3
    )
    assert -1.0 <= reward.score <= 1.0
    assert 0.0 <= reward.partial_progress <= 1.0
    print("  ✓ Reward model: PASS")
    
    # Test EnvironmentState model
    state = EnvironmentState(
        current_task="test",
        step_count=0,
        task_progress=0.0
    )
    assert isinstance(state.step_count, int)
    assert 0.0 <= state.task_progress <= 1.0
    print("  ✓ EnvironmentState model: PASS")


def validate_api():
    """Validate OpenEnv API (step/reset/state)."""
    print("\n✓ Validating OpenEnv API...")
    
    # Test reset()
    env = AutoFixEnvironment(task_id="file_internet_complaint")
    obs = env.reset()
    assert isinstance(obs, Observation), "reset() must return Observation"
    print("  ✓ reset() returns Observation: PASS")
    
    # Test step()
    action = Action(action_type=ActionType.READ, target="page")
    result = env.step(action)
    assert len(result) == 4, "step() must return (obs, reward, done, info)"
    obs, reward, done, info = result
    assert isinstance(obs, Observation), "step() obs must be Observation"
    assert isinstance(reward, Reward), "step() reward must be Reward"
    assert isinstance(done, bool), "step() done must be bool"
    assert isinstance(info, dict), "step() info must be dict"
    print("  ✓ step() returns (Observation, Reward, bool, dict): PASS")
    
    # Test state()
    state = env.state()
    assert isinstance(state, EnvironmentState), "state() must return EnvironmentState"
    print("  ✓ state() returns EnvironmentState: PASS")
    
    # Test all 3 tasks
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
    print(f"  ✓ All {len(tasks)} tasks initialize correctly: PASS")


def validate_graders():
    """Validate task graders."""
    print("\n✓ Validating task graders...")
    
    # Check all 3 tasks have graders
    assert len(TASK_GRADERS) >= 3, "Must have at least 3 tasks"
    print(f"  ✓ {len(TASK_GRADERS)} tasks registered: PASS")
    
    # Check difficulty levels
    difficulties = {
        "file_internet_complaint": "easy",
        "compare_service_prices": "medium",
        "cancel_subscription": "hard"
    }
    for task_id, expected_difficulty in difficulties.items():
        grader = get_grader(task_id)
        assert grader.difficulty == expected_difficulty
        assert grader.task_id == task_id
    print("  ✓ Task difficulties (easy/medium/hard): PASS")
    
    # Check graders return 0.0-1.0
    for task_id in TASK_GRADERS:
        grader = get_grader(task_id)
        score = grader.grade([], {})
        assert 0.0 <= score <= 1.0, f"Grader for {task_id} must return 0.0-1.0"
    print("  ✓ Graders return scores 0.0-1.0: PASS")


def validate_reward_function():
    """Validate reward function provides meaningful signals."""
    print("\n✓ Validating reward function...")
    
    env = AutoFixEnvironment(task_id="file_internet_complaint")
    env.reset()
    
    # Test positive reward
    action = Action(action_type=ActionType.NAVIGATE, target="complaint")
    obs, reward, done, info = env.step(action)
    assert reward.partial_progress > 0, "Must provide partial progress"
    print("  ✓ Positive rewards for correct actions: PASS")
    
    # Test negative reward
    action = Action(action_type=ActionType.NAVIGATE, target="nonexistent")
    obs, reward, done, info = env.step(action)
    assert reward.score < 0, "Must penalize invalid actions"
    assert reward.penalty_reason is not None, "Must provide penalty reason"
    print("  ✓ Negative rewards for invalid actions: PASS")
    
    # Test infinite loop detection
    env = AutoFixEnvironment(task_id="file_internet_complaint")
    env.reset()
    for _ in range(3):
        action = Action(action_type=ActionType.READ, target="page")
        obs, reward, done, info = env.step(action)
    assert reward.penalty_reason == "infinite_loop_detected" or reward.score < 0
    print("  ✓ Infinite loop detection: PASS")
    
    # Test partial progress accumulation
    env = AutoFixEnvironment(task_id="file_internet_complaint")
    env.reset()
    action = Action(action_type=ActionType.NAVIGATE, target="complaint")
    obs1, r1, _, _ = env.step(action)
    action = Action(action_type=ActionType.CLICK, target="category_internet_speed")
    obs2, r2, _, _ = env.step(action)
    assert r1.partial_progress > 0 or r2.partial_progress > 0
    print("  ✓ Partial progress signals: PASS")


def validate_openenv_yaml():
    """Validate openenv.yaml exists and has required fields."""
    print("\n✓ Validating openenv.yaml...")
    
    yaml_path = Path(__file__).parent / "openenv.yaml"
    assert yaml_path.exists(), "openenv.yaml must exist"
    
    import yaml
    with open(yaml_path) as f:
        config = yaml.safe_load(f)
    
    assert "name" in config, "openenv.yaml must have 'name'"
    assert "version" in config, "openenv.yaml must have 'version'"
    assert "description" in config, "openenv.yaml must have 'description'"
    assert "observation_space" in config, "openenv.yaml must have 'observation_space'"
    assert "action_space" in config, "openenv.yaml must have 'action_space'"
    assert "reward_space" in config, "openenv.yaml must have 'reward_space'"
    assert "tasks" in config, "openenv.yaml must have 'tasks'"
    assert len(config["tasks"]) >= 3, "Must have at least 3 tasks"
    print("  ✓ openenv.yaml has all required fields: PASS")


def validate_baseline_script():
    """Validate baseline inference script."""
    print("\n✓ Validating baseline inference script...")
    
    script_path = Path(__file__).parent / "baseline_inference.py"
    assert script_path.exists(), "baseline_inference.py must exist"
    
    # Check it uses OpenAI API
    content = script_path.read_text()
    assert "OPENAI_API_KEY" in content, "Must read OPENAI_API_KEY"
    assert "openai" in content.lower(), "Must use OpenAI library"
    print("  ✓ Uses OpenAI API client: PASS")
    
    # Check it runs in mock mode
    import subprocess
    result = subprocess.run(
        [sys.executable, str(script_path), "--mock"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent
    )
    assert result.returncode == 0, f"Mock mode must run: {result.stderr}"
    assert "Average score" in result.stdout, "Must output average score"
    print("  ✓ Runs in mock mode with reproducible scores: PASS")


def validate_docker():
    """Validate Dockerfile."""
    print("\n✓ Validating Dockerfile...")
    
    dockerfile_path = Path(__file__).parent / "Dockerfile"
    assert dockerfile_path.exists(), "Dockerfile must exist"
    
    content = dockerfile_path.read_text()
    assert "FROM python" in content, "Must use Python base image"
    assert "EXPOSE" in content, "Must expose port"
    assert "CMD" in content, "Must have CMD instruction"
    print("  ✓ Dockerfile exists with required fields: PASS")


def validate_readme():
    """Validate README has required sections."""
    print("\n✓ Validating README.md...")
    
    readme_path = Path(__file__).parent / "README.md"
    assert readme_path.exists(), "README.md must exist"
    
    content = readme_path.read_text().lower()
    required_sections = [
        "description",
        "action space",
        "observation space",
        "task",
        "setup",
        "baseline score"
    ]
    
    for section in required_sections:
        assert section in content, f"README must include '{section}'"
    print(f"  ✓ README includes all required sections: PASS")


def validate_hf_space():
    """Validate Hugging Face Space configuration."""
    print("\n✓ Validating HF Space configuration...")
    
    # Check Dockerfile exists (HF Space with Docker SDK)
    dockerfile_path = Path(__file__).parent / "Dockerfile"
    assert dockerfile_path.exists(), "Dockerfile required for HF Space"
    
    # Check openenv tag in openenv.yaml
    import yaml
    yaml_path = Path(__file__).parent / "openenv.yaml"
    with open(yaml_path) as f:
        config = yaml.safe_load(f)
    
    tags = config.get("tags", [])
    assert "openenv" in tags, "Must have 'openenv' tag"
    print("  ✓ HF Space configuration: PASS")


def main():
    """Run all validations."""
    print("="*60)
    print("OpenEnv Validation - AutoFix Environment")
    print("="*60)
    
    try:
        validate_models()
        validate_api()
        validate_graders()
        validate_reward_function()
        validate_openenv_yaml()
        validate_baseline_script()
        validate_docker()
        validate_readme()
        validate_hf_space()
        
        print("\n" + "="*60)
        print("✅ ALL VALIDATIONS PASSED!")
        print("="*60)
        print("\nThe AutoFix environment meets all OpenEnv specifications.")
        print("Ready for deployment to Hugging Face Spaces.")
        return 0
        
    except AssertionError as e:
        print(f"\n❌ VALIDATION FAILED: {e}")
        return 1
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
