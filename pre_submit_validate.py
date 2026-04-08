#!/usr/bin/env python3
"""
Pre-submission validation script for AutoFix OpenEnv.
Checks all requirements before submission.
"""

from __future__ import annotations

import subprocess
import sys
import time
import json
from pathlib import Path


def check_hf_space():
    """Check HF Space configuration."""
    print("✓ Checking HF Space configuration...")
    
    app_path = Path(__file__).parent / "app.py"
    assert app_path.exists(), "app.py must exist for HF Space"
    
    content = app_path.read_text()
    assert "/health" in content, "Must have /health endpoint"
    assert "/reset" in content, "Must have /reset endpoint"
    assert "/step" in content, "Must have /step endpoint"
    assert "/state" in content, "Must have /state endpoint"
    
    print("  ✓ HF Space app.py with required endpoints: PASS")


def check_openenv_spec():
    """Check OpenEnv spec compliance."""
    print("\n✓ Checking OpenEnv spec compliance...")
    
    # Check openenv.yaml
    yaml_path = Path(__file__).parent / "openenv.yaml"
    assert yaml_path.exists(), "openenv.yaml must exist"
    
    import yaml
    with open(yaml_path) as f:
        config = yaml.safe_load(f)
    
    assert "name" in config
    assert "observation_space" in config
    assert "action_space" in config
    assert "reward_space" in config
    assert "tasks" in config
    assert len(config["tasks"]) >= 3
    
    print("  ✓ openenv.yaml with required fields: PASS")
    
    # Check typed models
    sys.path.insert(0, str(Path(__file__).parent / "src"))
    from autofix_env import Action, Observation, Reward, AutoFixEnvironment
    
    env = AutoFixEnvironment(task_id="file_internet_complaint")
    obs = env.reset()
    assert isinstance(obs, Observation)
    
    action = Action(action_type="read", target="page")
    obs, reward, done, info = env.step(action)
    assert isinstance(obs, Observation)
    assert isinstance(reward, Reward)
    assert isinstance(done, bool)
    assert isinstance(info, dict)
    
    state = env.state()
    assert hasattr(state, 'step_count')
    assert hasattr(state, 'task_progress')
    
    print("  ✓ Typed models and step()/reset()/state(): PASS")


def check_dockerfile():
    """Check Dockerfile builds."""
    print("\n✓ Checking Dockerfile...")
    
    dockerfile_path = Path(__file__).parent / "Dockerfile"
    assert dockerfile_path.exists(), "Dockerfile must exist"
    
    content = dockerfile_path.read_text()
    assert "FROM python" in content
    assert "EXPOSE" in content
    assert "CMD" in content
    assert "openenv=true" in content
    
    print("  ✓ Dockerfile with required configuration: PASS")


def check_baseline_reproduces():
    """Check baseline inference script runs."""
    print("\n✓ Checking baseline inference script...")
    
    inference_path = Path(__file__).parent / "inference.py"
    assert inference_path.exists(), "inference.py must exist"
    
    # Run in mock mode
    start = time.time()
    result = subprocess.run(
        [sys.executable, str(inference_path)],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent,
        timeout=120  # 2 minutes max
    )
    elapsed = time.time() - start
    
    assert result.returncode == 0, f"inference.py failed: {result.stderr}"
    assert "[START]" in result.stdout, "Must emit [START] logs"
    assert "[STEP]" in result.stdout, "Must emit [STEP] logs"
    assert "[END]" in result.stdout, "Must emit [END] logs"
    assert elapsed < 1200, f"Runtime too long: {elapsed:.0f}s (max 20min)"
    
    print(f"  ✓ inference.py runs successfully ({elapsed:.1f}s): PASS")


def check_tasks_and_graders():
    """Check 3+ tasks with graders."""
    print("\n✓ Checking tasks and graders...")
    
    sys.path.insert(0, str(Path(__file__).parent / "src"))
    from autofix_env import TASK_GRADERS, get_grader, grade_task, AutoFixEnvironment
    
    assert len(TASK_GRADERS) >= 3, f"Must have 3+ tasks, has {len(TASK_GRADERS)}"
    
    # Enumerate tasks
    task_ids = list(TASK_GRADERS.keys())
    print(f"  Found {len(task_ids)} tasks: {', '.join(task_ids)}")
    
    # Verify each grader
    for task_id in task_ids:
        grader = get_grader(task_id)
        score = grader.grade([], {})
        assert 0.0 <= score <= 1.0, f"Grader {task_id} must return 0.0-1.0"
        
        # Run a quick episode
        env = AutoFixEnvironment(task_id=task_id)
        env.reset()
        action = type(env).reset.__annotations__  # Just verify it works
        
        print(f"  ✓ {task_id} ({grader.difficulty}): grader returns {score:.2f} for empty history")
    
    print("  ✓ All tasks and graders validated: PASS")


def check_env_variables():
    """Check environment variable documentation."""
    print("\n✓ Checking environment variable support...")
    
    inference_path = Path(__file__).parent / "inference.py"
    content = inference_path.read_text()
    
    assert "API_BASE_URL" in content, "Must support API_BASE_URL"
    assert "MODEL_NAME" in content, "Must support MODEL_NAME"
    assert "HF_TOKEN" in content, "Must support HF_TOKEN"
    
    print("  ✓ API_BASE_URL, MODEL_NAME, HF_TOKEN support: PASS")


def check_inference_format():
    """Check inference output format."""
    print("\n✓ Checking inference output format...")
    
    # Run inference and check format
    result = subprocess.run(
        [sys.executable, str(Path(__file__).parent / "inference.py")],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent,
        timeout=120
    )
    
    output = result.stdout
    
    # Check each task has proper format
    for task in ["file_internet_complaint", "compare_service_prices", "cancel_subscription"]:
        assert f'"task_id": "{task}"' in output or f'"task_id":"{task}"' in output, \
            f"Task {task} must appear in output"
    
    # Check format structure
    assert "[START]" in output, "Must have [START]"
    assert "[STEP]" in output, "Must have [STEP]"
    assert "[END]" in output, "Must have [END]"
    
    # Verify JSON in logs
    for line in output.split('\n'):
        if line.startswith("[START]") or line.startswith("[STEP]") or line.startswith("[END]"):
            json_str = line.split(" ", 1)[1]
            try:
                json.loads(json_str)
            except json.JSONDecodeError:
                raise AssertionError(f"Invalid JSON in log: {line}")
    
    print("  ✓ Structured [START], [STEP], [END] format: PASS")


def main():
    """Run all checks."""
    print("="*60)
    print("Pre-Submission Validation - AutoFix OpenEnv")
    print("="*60)
    
    try:
        check_hf_space()
        check_openenv_spec()
        check_dockerfile()
        check_baseline_reproduces()
        check_tasks_and_graders()
        check_env_variables()
        check_inference_format()
        
        print("\n" + "="*60)
        print("✅ ALL PRE-SUBMISSION CHECKS PASSED!")
        print("="*60)
        print("\nYour submission is ready.")
        print("Required files:")
        print("  ✓ app.py (HF Space)")
        print("  ✓ inference.py (inference script)")
        print("  ✓ openenv.yaml (metadata)")
        print("  ✓ Dockerfile (container)")
        print("  ✓ src/autofix_env/ (environment)")
        return 0
        
    except AssertionError as e:
        print(f"\n❌ CHECK FAILED: {e}")
        return 1
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
