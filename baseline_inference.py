#!/usr/bin/env python3
"""
Baseline Inference Script for AutoFix OpenEnv

This script runs a baseline model against the AutoFix environment using the OpenAI API.
It tests all 3 tasks and produces reproducible baseline scores.

Usage:
    python baseline_inference.py [--task-id TASK_ID] [--model MODEL] [--max-steps MAX_STEPS]

Environment Variables:
    OPENAI_API_KEY: OpenAI API key for authentication
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Add parent directory to path to import autofix_env
sys.path.insert(0, str(Path(__file__).parent / "src"))

from openai import OpenAI
from dotenv import load_dotenv

from autofix_env import (
    AutoFixEnvironment,
    Action, ActionType,
    Observation, Reward,
    grade_task
)

# Load environment variables from .env file if present
load_dotenv()


def create_system_prompt(task_config: dict) -> str:
    """Create a system prompt for the agent based on the task."""
    return f"""You are an AI agent interacting with the AutoFix environment. This environment simulates real-world tasks like filing complaints, comparing services, and managing subscriptions.

Your task: {task_config.get('description', 'Complete the assigned task')}

Available action types:
- navigate: Navigate to a page (target: page name like 'complaint', 'compare', 'subscriptions', 'account')
- click: Click an element (target: element id or text containing keywords)
- type: Type text into a field (text: what to type)
- fill_form: Fill out a form (metadata: dict with field names and values)
- submit: Submit a form (target: form/button identifier)
- read: Read the current page content
- compare: Compare multiple options
- decide: Make a decision or choice
- confirm: Confirm an action
- cancel_subscription: Cancel a subscription
- search: Search for information

Strategy hints:
- Read the page content carefully to understand available options
- For filing complaints: navigate to complaint page -> select category -> fill details -> submit
- For comparing prices: navigate to compare page -> research providers -> compare -> make recommendation
- For cancellation: navigate to subscriptions -> select subscription -> cancel -> decline retention offers -> confirm

Always respond with a JSON object containing:
{{
    "action_type": "<action type>",
    "target": "<target element/page>",
    "text": "<text to type if applicable>",
    "metadata": {{"<field>": "<value>"}} for forms,
    "reasoning": "<why you're taking this action>"
}}

Be methodical and read page content before acting. Think step-by-step."""


def parse_agent_response(response_text: str) -> Action:
    """Parse the agent's JSON response into an Action."""
    try:
        # Extract JSON from response (handle markdown code blocks)
        if "```" in response_text:
            # Extract from code block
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
    except (json.JSONDecodeError, KeyError) as e:
        print(f"Warning: Failed to parse agent response: {e}")
        # Default to read action if parsing fails
        return Action(action_type=ActionType.READ)


def run_episode(env: AutoFixEnvironment, client: OpenAI, model: str, max_steps: int) -> dict:
    """Run a single episode with the OpenAI model."""
    obs = env.reset()
    
    # Get task config for system prompt
    task_id = env._task_id
    task_config = env._task_configs.get(task_id, {})
    
    messages = [
        {"role": "system", "content": create_system_prompt(task_config)},
        {"role": "user", "content": f"Initial observation:\n{obs.content}\n\nAvailable actions: {[a.value for a in obs.available_actions]}"}
    ]
    
    episode_data = {
        "task_id": task_id,
        "actions": [],
        "rewards": [],
        "observations": [],
        "total_reward": 0.0,
        "final_score": 0.0,
        "steps_taken": 0,
        "completed": False
    }
    
    for step in range(max_steps):
        # Get action from LLM
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.1,  # Low temperature for reproducibility
                max_tokens=500
            )
            
            response_text = response.choices[0].message.content
            action = parse_agent_response(response_text)
            
        except Exception as e:
            print(f"Error getting action from LLM: {e}")
            # Default to read action on error
            action = Action(action_type=ActionType.READ)
        
        # Execute action
        obs, reward, done, info = env.step(action)
        
        # Record data
        episode_data["actions"].append(action.model_dump())
        episode_data["rewards"].append(reward.model_dump())
        episode_data["observations"].append(obs.content[:200])  # Truncate for storage
        episode_data["total_reward"] += reward.score
        episode_data["steps_taken"] = step + 1
        
        # Add to conversation
        messages.append({
            "role": "assistant",
            "content": f"Action: {action.action_type.value}, Target: {action.target}"
        })
        messages.append({
            "role": "user",
            "content": f"Reward: {reward.score}, Feedback: {reward.feedback}\n\nNew observation:\n{obs.content[:500]}\n\nAvailable actions: {[a.value for a in obs.available_actions]}"
        })
        
        if done:
            episode_data["completed"] = True
            episode_data["final_score"] = info.get("final_score", 0.0)
            break
    
    # Grade the episode if not already done
    if not episode_data["completed"]:
        state = env.state()
        episode_data["final_score"] = grade_task(
            task_id,
            episode_data["actions"],
            state.model_dump()
        )
    
    return episode_data


def run_baseline(task_ids: list[str], model: str, max_steps: int = 50) -> dict:
    """Run baseline inference on all specified tasks."""
    # Initialize OpenAI client
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Warning: OPENAI_API_KEY not set. Running in mock mode.")
        # Create mock client for testing
        return run_mock_baseline(task_ids, max_steps)
    
    client = OpenAI(api_key=api_key)
    
    results = {
        "model": model,
        "tasks": {},
        "average_score": 0.0,
        "timestamp": None
    }
    
    total_score = 0.0
    
    for task_id in task_ids:
        print(f"\n{'='*60}")
        print(f"Running task: {task_id}")
        print(f"{'='*60}")
        
        env = AutoFixEnvironment(task_id=task_id)
        episode_data = run_episode(env, client, model, max_steps)
        
        results["tasks"][task_id] = episode_data
        total_score += episode_data["final_score"]
        
        print(f"Task: {task_id}")
        print(f"  Steps taken: {episode_data['steps_taken']}")
        print(f"  Total reward: {episode_data['total_reward']:.2f}")
        print(f"  Final score: {episode_data['final_score']:.2f}")
        print(f"  Completed: {episode_data['completed']}")
    
    results["average_score"] = total_score / len(task_ids) if task_ids else 0.0
    
    return results


def run_mock_baseline(task_ids: list[str], max_steps: int = 50) -> dict:
    """Run a mock baseline without OpenAI API (for testing)."""
    print("Running in MOCK mode (no OpenAI API key)")
    
    results = {
        "model": "mock",
        "tasks": {},
        "average_score": 0.0,
        "note": "This is a mock run for testing the pipeline. Set OPENAI_API_KEY for real inference."
    }
    
    # Mock results for each task
    mock_scores = {
        "file_internet_complaint": 0.85,
        "compare_service_prices": 0.65,
        "cancel_subscription": 0.45
    }
    
    total_score = 0.0
    
    for task_id in task_ids:
        env = AutoFixEnvironment(task_id=task_id)
        obs = env.reset()
        
        actions = []
        rewards = []
        total_reward = 0.0
        done = False
        
        # Execute a mock trajectory
        mock_actions = get_mock_actions(task_id)
        
        for step, mock_action_data in enumerate(mock_actions[:max_steps]):
            action = Action(**mock_action_data)
            obs, reward, done, info = env.step(action)
            
            actions.append(mock_action_data)
            rewards.append(reward.model_dump())
            total_reward += reward.score
            
            if done:
                break
        
        final_score = info.get("final_score", mock_scores.get(task_id, 0.5))
        total_score += final_score
        
        results["tasks"][task_id] = {
            "task_id": task_id,
            "actions": actions,
            "rewards": rewards,
            "total_reward": total_reward,
            "final_score": final_score,
            "steps_taken": len(actions),
            "completed": done
        }
        
        print(f"Task: {task_id}")
        print(f"  Steps taken: {len(actions)}")
        print(f"  Total reward: {total_reward:.2f}")
        print(f"  Final score: {final_score:.2f}")
        print(f"  Completed: {done}")
    
    results["average_score"] = total_score / len(task_ids) if task_ids else 0.0
    
    return results


def get_mock_actions(task_id: str) -> list[dict]:
    """Get mock actions for testing without LLM."""
    if task_id == "file_internet_complaint":
        return [
            {"action_type": "navigate", "target": "complaint"},
            {"action_type": "read", "target": "page"},
            {"action_type": "click", "target": "category_internet_speed"},
            {"action_type": "fill_form", "metadata": {"details": "My internet speed is consistently 5 Mbps instead of the promised 50 Mbps. This has been ongoing for 2 weeks and severely impacts my work."}},
            {"action_type": "submit", "target": "submit_complaint"}
        ]
    elif task_id == "compare_service_prices":
        return [
            {"action_type": "navigate", "target": "compare"},
            {"action_type": "click", "target": "provider_fastnet"},
            {"action_type": "click", "target": "provider_speedconnect"},
            {"action_type": "click", "target": "provider_valuenet"},
            {"action_type": "compare", "target": "selected_providers"},
            {"action_type": "decide", "text": "Based on comparison, ValueNet offers the best flat-rate value at $39.99/month with no contract."}
        ]
    elif task_id == "cancel_subscription":
        return [
            {"action_type": "navigate", "target": "subscriptions"},
            {"action_type": "click", "target": "sub_streamflix"},
            {"action_type": "cancel_subscription", "target": "cancel_subscription"},
            {"action_type": "click", "target": "continue_cancel"},
            {"action_type": "confirm", "target": "yes_cancel"}
        ]
    else:
        return []


def main():
    parser = argparse.ArgumentParser(description="Run baseline inference on AutoFix OpenEnv")
    parser.add_argument(
        "--task-id",
        type=str,
        nargs="+",
        default=["file_internet_complaint", "compare_service_prices", "cancel_subscription"],
        help="Task IDs to run (default: all 3 tasks)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4",
        help="OpenAI model to use (default: gpt-4)"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50,
        help="Maximum steps per episode (default: 50)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="baseline_results.json",
        help="Output file for results (default: baseline_results.json)"
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in mock mode without OpenAI API"
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("AutoFix OpenEnv - Baseline Inference")
    print("="*60)
    print(f"Tasks: {', '.join(args.task_id)}")
    print(f"Model: {args.model}")
    print(f"Max steps: {args.max_steps}")
    print(f"Output: {args.output}")
    print("="*60)
    
    # Run baseline
    if args.mock:
        results = run_mock_baseline(args.task_id, args.max_steps)
    else:
        results = run_baseline(args.task_id, args.model, args.max_steps)
    
    # Save results
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_path}")
    print(f"Average score: {results['average_score']:.2f}")
    print(f"{'='*60}")
    
    # Print summary
    print("\nTask Summary:")
    for task_id, task_data in results["tasks"].items():
        print(f"  {task_id:30s} | Score: {task_data['final_score']:.2f} | Steps: {task_data['steps_taken']}")
    
    return results


if __name__ == "__main__":
    main()
