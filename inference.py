#!/usr/bin/env python3
"""
Inference script for AutoFix OpenEnv
Meets all submission requirements:
- Uses OpenAI Client with API_BASE_URL, MODEL_NAME, HF_TOKEN
- Emits structured [START], [STEP], [END] logs
- Runs on vcpu=2, memory=8gb
- Runtime < 20 minutes
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from openai import OpenAI
from dotenv import load_dotenv

from autofix_env import (
    AutoFixEnvironment,
    Action, ActionType,
    Observation, Reward,
    grade_task
)

# Load environment variables
load_dotenv()

# Required environment variables
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-3.5-turbo")
HF_TOKEN = os.getenv("HF_TOKEN", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", HF_TOKEN or "mock-key")

# Task list
TASKS = [
    "file_internet_complaint",
    "compare_service_prices",
    "cancel_subscription"
]

# Maximum steps per task
MAX_STEPS = 50


def log_start(task_id: str, model: str, max_steps: int):
    """Log [START] event."""
    event = {
        "event": "START",
        "task_id": task_id,
        "model": model,
        "max_steps": max_steps,
        "api_base_url": API_BASE_URL
    }
    print(f"[START] {json.dumps(event)}")


def log_step(step: int, action: dict, reward: float, feedback: str, 
             partial_progress: float, done: bool, task_progress: float):
    """Log [STEP] event."""
    event = {
        "event": "STEP",
        "step": step,
        "action": action,
        "reward": round(reward, 4),
        "feedback": feedback,
        "partial_progress": round(partial_progress, 4),
        "done": done,
        "task_progress": round(task_progress, 4)
    }
    print(f"[STEP] {json.dumps(event)}")


def log_end(task_id: str, total_steps: int, total_reward: float, 
            final_score: float, success: bool):
    """Log [END] event."""
    event = {
        "event": "END",
        "task_id": task_id,
        "total_steps": total_steps,
        "total_reward": round(total_reward, 4),
        "final_score": round(final_score, 4),
        "success": success
    }
    print(f"[END] {json.dumps(event)}")


def create_system_prompt(task_config: dict) -> str:
    """Create system prompt for the agent."""
    return f"""You are an AI agent completing tasks in the AutoFix environment.

Task: {task_config.get('description', 'Complete the assigned task')}
Difficulty: {task_config.get('difficulty', 'unknown')}

Available action types:
- navigate: Navigate to a page (target: page name)
- click: Click an element (target: element id)
- type: Type text (text: content to type)
- fill_form: Fill form (metadata: dict with fields)
- submit: Submit form (target: form id)
- read: Read page content
- compare: Compare options
- decide: Make a decision
- confirm: Confirm action
- cancel_subscription: Cancel subscription
- search: Search for info

Strategy:
1. Read page content first
2. Navigate to correct section
3. Complete required fields/actions
4. Submit/confirm when ready

Respond with JSON only:
{{"action_type": "...", "target": "...", "text": "...", "metadata": {{}}, "reasoning": "..."}}"""


def parse_action(response_text: str) -> Action:
    """Parse LLM response into Action."""
    try:
        # Extract JSON from response
        if "```" in response_text:
            parts = response_text.split("```")
            for part in parts:
                if part.strip().startswith("{"):
                    response_text = part.strip()
                    break
        
        data = json.loads(response_text)
        
        action_type_str = data.get("action_type", "read")
        try:
            action_type = ActionType(action_type_str)
        except ValueError:
            action_type = ActionType.READ
        
        return Action(
            action_type=action_type,
            target=data.get("target"),
            text=data.get("text"),
            parameters=data.get("parameters", {}),
            metadata=data.get("metadata", {})
        )
    except Exception as e:
        print(f"Warning: Failed to parse response: {e}", file=sys.stderr)
        return Action(action_type=ActionType.READ)


def get_mock_actions(task_id: str) -> list[dict]:
    """Get mock actions for testing without LLM."""
    actions = {
        "file_internet_complaint": [
            {"action_type": "navigate", "target": "complaint"},
            {"action_type": "read", "target": "page"},
            {"action_type": "click", "target": "category_internet_speed"},
            {"action_type": "fill_form", "text": "", "metadata": {
                "details": "My internet speed is consistently 5 Mbps instead of promised 50 Mbps. This has been ongoing for 2 weeks."
            }},
            {"action_type": "submit", "target": "submit_complaint"}
        ],
        "compare_service_prices": [
            {"action_type": "navigate", "target": "compare"},
            {"action_type": "click", "target": "provider_fastnet"},
            {"action_type": "click", "target": "provider_speedconnect"},
            {"action_type": "click", "target": "provider_valuenet"},
            {"action_type": "compare", "target": "selected_providers"},
            {"action_type": "decide", "text": "ValueNet offers best value at $39.99/month with no contract."}
        ],
        "cancel_subscription": [
            {"action_type": "navigate", "target": "subscriptions"},
            {"action_type": "click", "target": "sub_streamflix"},
            {"action_type": "cancel_subscription", "target": "cancel_subscription"},
            {"action_type": "click", "target": "continue_cancel"},
            {"action_type": "confirm", "target": "yes_cancel"}
        ]
    }
    return actions.get(task_id, [])


def run_task_with_llm(env: AutoFixEnvironment, client: OpenAI, model: str) -> dict:
    """Run a single task with LLM."""
    task_id = env._task_id
    task_config = env._task_configs.get(task_id, {})
    
    obs = env.reset()
    
    # Log START
    log_start(task_id, model, MAX_STEPS)
    
    messages = [
        {"role": "system", "content": create_system_prompt(task_config)},
        {"role": "user", "content": f"Initial observation:\n{obs.content}\n\nAvailable actions: {[a.value for a in obs.available_actions]}"}
    ]
    
    total_reward = 0.0
    steps_taken = 0
    done = False
    final_score = 0.0
    
    for step in range(MAX_STEPS):
        try:
            # Get action from LLM
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.1,
                max_tokens=300,
                timeout=30
            )
            
            response_text = response.choices[0].message.content
            action = parse_action(response_text)
            
        except Exception as e:
            print(f"Error getting LLM response: {e}", file=sys.stderr)
            action = Action(action_type=ActionType.READ)
        
        # Execute action
        obs, reward, done, info = env.step(action)
        
        total_reward += reward.score
        steps_taken = step + 1
        
        # Log STEP
        log_step(
            step=steps_taken,
            action=action.model_dump(),
            reward=reward.score,
            feedback=reward.feedback,
            partial_progress=reward.partial_progress,
            done=done,
            task_progress=info.get("task_progress", 0.0)
        )
        
        # Update conversation
        messages.append({
            "role": "assistant",
            "content": f"Action: {action.action_type.value}"
        })
        messages.append({
            "role": "user",
            "content": f"Reward: {reward.score}, Feedback: {reward.feedback}\n\nObservation:\n{obs.content[:300]}"
        })
        
        if done:
            final_score = info.get("final_score", 0.0)
            break
    
    # Grade if not done
    if not done:
        state = env.state()
        final_score = grade_task(task_id, env._action_history, state.model_dump())
    
    success = final_score >= 0.5
    
    # Log END
    log_end(task_id, steps_taken, total_reward, final_score, success)
    
    return {
        "task_id": task_id,
        "total_steps": steps_taken,
        "total_reward": total_reward,
        "final_score": final_score,
        "success": success
    }


def run_task_mock(env: AutoFixEnvironment) -> dict:
    """Run a single task with mock actions (no LLM)."""
    task_id = env._task_id
    
    obs = env.reset()
    
    # Log START
    log_start(task_id, "mock", MAX_STEPS)
    
    mock_actions = get_mock_actions(task_id)
    total_reward = 0.0
    steps_taken = 0
    done = False
    final_score = 0.0
    
    for step, action_data in enumerate(mock_actions):
        action = Action(**action_data)
        obs, reward, done, info = env.step(action)
        
        total_reward += reward.score
        steps_taken = step + 1
        
        # Log STEP
        log_step(
            step=steps_taken,
            action=action_data,
            reward=reward.score,
            feedback=reward.feedback,
            partial_progress=reward.partial_progress,
            done=done,
            task_progress=info.get("task_progress", 0.0)
        )
        
        if done:
            final_score = info.get("final_score", 0.0)
            break
    
    # Grade if not done
    if not done:
        state = env.state()
        final_score = grade_task(task_id, env._action_history, state.model_dump())
    
    success = final_score >= 0.5
    
    # Log END
    log_end(task_id, steps_taken, total_reward, final_score, success)
    
    return {
        "task_id": task_id,
        "total_steps": steps_taken,
        "total_reward": total_reward,
        "final_score": final_score,
        "success": success
    }


def main():
    """Main inference function."""
    print("="*60, flush=True)
    print("AutoFix OpenEnv - Inference", flush=True)
    print("="*60, flush=True)
    print(f"API_BASE_URL: {API_BASE_URL}", flush=True)
    print(f"MODEL_NAME: {MODEL_NAME}", flush=True)
    print(f"HF_TOKEN: {'set' if HF_TOKEN else 'not set'}", flush=True)
    print(f"Tasks: {len(TASKS)}", flush=True)
    print("="*60, flush=True)
    
    start_time = time.time()
    results = []
    
    # Determine if using mock or real LLM
    use_mock = OPENAI_API_KEY == "mock-key" or not OPENAI_API_KEY
    
    for task_id in TASKS:
        print(f"\n{'='*60}", flush=True)
        print(f"Running task: {task_id}", flush=True)
        print(f"{'='*60}", flush=True)
        
        try:
            env = AutoFixEnvironment(task_id=task_id)
            
            if use_mock:
                result = run_task_mock(env)
            else:
                client = OpenAI(
                    api_key=OPENAI_API_KEY,
                    base_url=API_BASE_URL
                )
                result = run_task_with_llm(env, client, MODEL_NAME)
            
            results.append(result)
            
            print(f"✓ Task {task_id} completed", flush=True)
            print(f"  Steps: {result['total_steps']}", flush=True)
            print(f"  Score: {result['final_score']:.4f}", flush=True)
            print(f"  Success: {result['success']}", flush=True)
            
        except Exception as e:
            print(f"✗ Task {task_id} failed: {e}", file=sys.stderr, flush=True)
            results.append({
                "task_id": task_id,
                "total_steps": 0,
                "total_reward": 0.0,
                "final_score": 0.0,
                "success": False
            })
    
    elapsed = time.time() - start_time
    
    # Summary
    print(f"\n{'='*60}", flush=True)
    print("INFERENCE COMPLETE", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"Total tasks: {len(results)}", flush=True)
    print(f"Successful: {sum(1 for r in results if r['success'])}", flush=True)
    print(f"Average score: {sum(r['final_score'] for r in results) / len(results):.4f}", flush=True)
    print(f"Total time: {elapsed:.2f}s", flush=True)
    print(f"{'='*60}", flush=True)
    
    # Save results
    output = {
        "results": results,
        "summary": {
            "total_tasks": len(results),
            "successful": sum(1 for r in results if r['success']),
            "average_score": sum(r['final_score'] for r in results) / len(results),
            "total_time": elapsed
        }
    }
    
    output_file = Path(__file__).parent / "baseline_results.json"
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"Results saved to: {output_file}", flush=True)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
