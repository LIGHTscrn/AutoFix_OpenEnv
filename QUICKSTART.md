# 🚀 Quick Start Guide - AutoFix OpenEnv

## Installation

```bash
# Navigate to project
cd /home/testuser/Desktop/OpenEnv_HK

# Install dependencies
pip install -e .

# Verify installation
python -c "from autofix_env import AutoFixEnvironment; print('✅ Installed')"
```

## Run Tests

```bash
# Run full test suite
python -m pytest tests/test_environment.py -v

# Expected: 25/25 tests passing
```

## Validate OpenEnv Compliance

```bash
# Run validation script
python validate_openenv.py

# Expected: ✅ ALL VALIDATIONS PASSED!
```

## Run Baseline Inference

```bash
# Mock mode (no API key needed)
python baseline_inference.py --mock

# Expected output:
# Average score: 0.73
# Task Summary:
#   file_internet_complaint   | Score: 0.70 | Steps: 5
#   compare_service_prices    | Score: 0.70 | Steps: 6
#   cancel_subscription       | Score: 0.80 | Steps: 5
```

## Use the Environment

```python
from autofix_env import AutoFixEnvironment, Action, ActionType

# Initialize environment
env = AutoFixEnvironment(task_id="file_internet_complaint")

# Reset to get initial observation
obs = env.reset()
print(f"Task: {obs.page_title}")
print(f"Available actions: {obs.available_actions}")

# Run an episode
done = False
while not done:
    # Create an action
    action = Action(
        action_type=ActionType.NAVIGATE,
        target="complaint"
    )
    
    # Step the environment
    obs, reward, done, info = env.step(action)
    
    print(f"Reward: {reward.score}")
    print(f"Progress: {info['task_progress']:.2f}")
    
    if done:
        print(f"Final score: {info['final_score']:.2f}")
```

## Build and Run Docker

```bash
# Build Docker image
docker build -t autofix-openenv .

# Run container
docker run -p 7860:7860 autofix-openenv

# Test the server
curl http://localhost:7860/health
# Expected: {"status": "healthy"}
```

## Deploy to Hugging Face Spaces

1. Create a new HF Space with **Docker** SDK
2. Push this repository to your Space
3. The Space will auto-build from the Dockerfile
4. Add `openenv` tag to Space metadata

## Project Structure

```
OpenEnv_HK/
├── src/autofix_env/          # Main package
│   ├── __init__.py           # Package exports
│   ├── models.py             # Pydantic models (Action, Observation, Reward)
│   ├── environment.py        # Core environment (step/reset/state)
│   ├── tasks.py              # Task definitions and graders
│   └── server.py             # FastAPI server for HTTP API
├── tests/
│   └── test_environment.py   # 25 comprehensive tests
├── baseline_inference.py     # Baseline inference with OpenAI API
├── validate_openenv.py       # OpenEnv spec validation
├── requirements.txt          # Python dependencies
├── setup.py                  # Package setup
├── openenv.yaml              # OpenEnv metadata
├── Dockerfile                # Docker configuration
├── .dockerignore             # Docker build optimization
├── README.md                 # Full documentation
└── COMPLIANCE.md             # Requirements compliance checklist
```

## Available Tasks

| Task | Difficulty | Description |
|------|-----------|-------------|
| `file_internet_complaint` | ⭐ Easy | File a complaint about slow internet speeds |
| `compare_service_prices` | ⭐⭐ Medium | Compare ISPs and identify best value |
| `cancel_subscription` | ⭐⭐⭐ Hard | Cancel subscription, handle retention offers |

## API Reference

### Environment Methods

- `reset(task_id=None) → Observation` - Reset environment
- `step(action: Action) → (Observation, Reward, bool, dict)` - Execute action
- `state() → EnvironmentState` - Get current state

### Key Models

- `Action` - Typed action with type, target, text, metadata
- `Observation` - Page content, available actions, context
- `Reward` - Score (-1.0 to 1.0), feedback, partial progress
- `EnvironmentState` - Full state with action history, progress

## Troubleshooting

### Tests fail
```bash
# Reinstall package
pip install -e . --force-reinstall

# Run specific test
python -m pytest tests/test_environment.py::TestTask1Easy -v
```

### Docker build fails
```bash
# Clean build
docker system prune -f
docker build --no-cache -t autofix-openenv .
```

### Baseline inference fails
```bash
# Check mock mode works
python baseline_inference.py --mock

# Set API key for real inference
export OPENAI_API_KEY="your-key"
```

## Resources

- **Full Documentation**: `README.md`
- **Compliance Checklist**: `COMPLIANCE.md`
- **OpenEnv Spec**: `openenv.yaml`
- **Task Requirements**: `Task_requirement/`

---

**Ready to build amazing AI agents! 🎉**
