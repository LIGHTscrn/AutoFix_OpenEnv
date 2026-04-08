# AutoFix OpenEnv

**An AI-powered autonomous agent environment for solving real-world friction tasks**

[![OpenEnv Compatible](https://img.shields.io/badge/OpenEnv-✓-blue)](https://github.com/openenv)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

---

## 📋 Table of Contents

- [Description & Motivation](#description--motivation)
- [Environment Overview](#environment-overview)
- [Action Space](#action-space)
- [Observation Space](#observation-space)
- [Tasks](#tasks)
  - [Task 1: File Internet Complaint (Easy)](#task-1-file-internet-complaint-easy)
  - [Task 2: Compare Service Prices (Medium)](#task-2-compare-service-prices-medium)
  - [Task 3: Cancel Subscription (Hard)](#task-3-cancel-subscription-hard)
- [Reward Function](#reward-function)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Baseline Scores](#baseline-scores)
- [Docker Deployment](#docker-deployment)
- [Hugging Face Spaces Deployment](#hugging-face-spaces-deployment)
- [API Reference](#api-reference)
- [Development](#development)
- [License](#license)

---

## Description & Motivation

In everyday life, users face repetitive and time-consuming problems such as:
- Filing complaints (internet issues, refunds, service delays)
- Comparing services and prices
- Managing subscriptions and bookings
- Navigating complex websites and processes

**AutoFix OpenEnv** simulates these real-world tasks in a structured environment where AI agents can learn to autonomously resolve user problems. Unlike toy environments or games, this environment models actual friction points that humans encounter daily.

The environment provides:
- **Realistic task simulation** based on common user pain points
- **Structured action space** with typed, semantic actions
- **Rich observations** including page content, available actions, and context
- **Meaningful rewards** with partial progress signals (not just binary success/failure)
- **Deterministic graders** for reproducible evaluation

---

## Environment Overview

AutoFix OpenEnv implements the full **OpenEnv specification**:

- **API**: `step(action) → (observation, reward, done, info)`, `reset() → observation`, `state() → EnvironmentState`
- **Typed Models**: Pydantic models for Observation, Action, and Reward
- **Metadata**: `openenv.yaml` with environment configuration
- **Validation**: Tested via `openenv validate`

The environment simulates a web portal where an AI agent must navigate pages, fill forms, make decisions, and complete tasks on behalf of users.

---

## Action Space

The agent can take the following **typed actions**:

| Action Type | Description | Example Target |
|-------------|-------------|----------------|
| `navigate` | Navigate to a page | `"complaint"`, `"compare"`, `"subscriptions"` |
| `click` | Click an element | `"category_internet_speed"`, `"submit_complaint"` |
| `type` | Type text into a field | `"My internet is very slow..."` |
| `fill_form` | Fill out a form with multiple fields | `{"details": "...", "category": "..."}` |
| `submit` | Submit a form | `"submit_complaint"` |
| `read` | Read current page content | `"page"` |
| `compare` | Compare multiple options | `"selected_providers"` |
| `decide` | Make a decision/choice | N/A |
| `confirm` | Confirm an action | `"yes_cancel"` |
| `cancel_subscription` | Cancel a subscription | `"cancel_subscription"` |
| `search` | Search for information | `"fastest internet plans"` |

**Action Model Schema:**
```python
class Action(BaseModel):
    action_type: ActionType       # Type of action to perform
    target: Optional[str]         # Target element, URL, or identifier
    text: Optional[str]           # Text to type or submit
    parameters: Optional[dict]    # Additional parameters
    metadata: Optional[dict]      # Action metadata (e.g., form fields)
```

---

## Observation Space

The environment returns **rich observations** including:

**Observation Model Schema:**
```python
class Observation(BaseModel):
    observation_type: ObservationType   # Type of observation
    content: str                        # Main content/text
    available_actions: List[ActionType] # Actions available in current state
    context: Optional[dict]             # Additional context (task, user, etc.)
    page_title: Optional[str]           # Current page title
    elements: Optional[List[dict]]      # Interactive elements (buttons, fields, links)
```

**Observation Types:**
- `PAGE_CONTENT`: General page content
- `FORM_FIELDS`: Available form fields to fill
- `CONFIRMATION`: Confirmation messages
- `COMPARISON`: Comparison results
- `SUBSCRIPTION_INFO`: Subscription details
- `MENU_OPTIONS`: Available navigation options

---

## Tasks

The environment includes **3 tasks** with increasing difficulty, each with a deterministic grader scoring 0.0–1.0.

### Task 1: File Internet Complaint (Easy)

**Description:** File a complaint about slow internet speeds with your ISP. Navigate to the complaint page, fill out the form with details, select the appropriate category, and submit. Receive a tracking number.

**Difficulty:** ⭐ Easy

**Success Criteria:**
- Navigated to complaint section (0.2)
- Filled out complaint form with required fields (0.3)
- Selected correct complaint category (0.1)
- Submitted the complaint (0.2)
- Received confirmation/tracking number (0.2)

**Max Steps:** 30

**Example Solution:**
1. Navigate to `"complaint"`
2. Click `"category_internet_speed"`
3. Fill form with complaint details
4. Submit complaint
5. Receive confirmation

---

### Task 2: Compare Service Prices (Medium)

**Description:** Compare internet service providers in your area. Research at least 3 different providers, gather information about their plans, pricing, and features. Identify the best value option.

**Difficulty:** ⭐⭐ Medium

**Success Criteria:**
- Navigated to comparison section (0.15)
- Gathered info on Provider 1 (0.15)
- Gathered info on Provider 2 (0.15)
- Gathered info on Provider 3 (0.15)
- Compared and analyzed pricing (0.15)
- Made recommendation/decision (0.25)

**Max Steps:** 50

**Example Solution:**
1. Navigate to `"compare"`
2. Research multiple providers (FastNet, SpeedConnect, ValueNet)
3. Compare selected providers
4. Make a recommendation

---

### Task 3: Cancel Subscription (Hard)

**Description:** Cancel your streaming service subscription. Navigate to account settings, find subscription management, go through the cancellation flow (including handling retention offers), and complete cancellation.

**Difficulty:** ⭐⭐⭐ Hard

**Success Criteria:**
- Navigated to account/subscription settings (0.15)
- Found subscription details (0.15)
- Initiated cancellation (0.15)
- Handled retention offer (declined or negotiated) (0.2)
- Confirmed cancellation (0.15)
- Received cancellation confirmation (0.2)

**Max Steps:** 50

**Example Solution:**
1. Navigate to `"subscriptions"`
2. Click on subscription to cancel
3. Initiate cancellation
4. Decline retention offer
5. Confirm cancellation
6. Receive confirmation

---

## Reward Function

The environment provides **meaningful rewards** with partial progress signals:

### Reward Model
```python
class Reward(BaseModel):
    score: float                # Step reward (-1.0 to 1.0)
    feedback: str               # Human-readable feedback
    partial_progress: float     # Progress toward completion (0.0 to 1.0)
    penalty_reason: Optional[str]  # Reason for penalty
```

### Reward Design Principles

**✅ Positive Rewards:**
- Progress toward task completion (+0.05 to +0.3 per step)
- Correct action selection (+0.1 to +0.25)
- Task completion bonuses (+0.2 to +0.35)

**❌ Penalties:**
- Invalid actions (-0.05 to -0.1)
- Incomplete form submission (-0.1)
- Unproductive actions (-0.05)
- Approaching step limit (-0.05 per step)

**📊 Partial Progress:**
Every action returns `partial_progress` indicating how much closer the agent is to completing the task. This provides dense learning signals even before task completion.

---

## Setup & Installation

### Prerequisites
- Python 3.10 or higher
- pip

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd OpenEnv_HK

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

---

## Usage

### Python API

```python
from autofix_env import AutoFixEnvironment, Action, ActionType

# Initialize environment with a specific task
env = AutoFixEnvironment(task_id="file_internet_complaint")

# Reset to get initial observation
obs = env.reset()
print(f"Task: {obs.page_title}")
print(f"Content: {obs.content}")
print(f"Available actions: {obs.available_actions}")

# Run an episode
done = False
while not done:
    # Your agent logic here
    action = Action(
        action_type=ActionType.NAVIGATE,
        target="complaint"
    )
    
    # Step the environment
    obs, reward, done, info = env.step(action)
    
    print(f"Action: {action.action_type}")
    print(f"Reward: {reward.score}, Feedback: {reward.feedback}")
    print(f"Progress: {info['task_progress']:.2f}")
    
    if done:
        print(f"Episode complete! Final score: {info['final_score']:.2f}")

# Get current state at any time
state = env.state()
print(f"Steps taken: {state.step_count}")
print(f"Task progress: {state.task_progress:.2f}")
```

### Running Baseline Inference

```bash
# Mock mode (no API key required)
python baseline_inference.py --mock

# With OpenAI API (set your API key first)
export OPENAI_API_KEY="your-api-key-here"
python baseline_inference.py --model gpt-4 --output results.json

# Run specific tasks
python baseline_inference.py --task-id file_internet_complaint --mock
```

---

## Baseline Scores

Baseline scores from mock inference (reproducible):

| Task | Difficulty | Score | Steps |
|------|------------|-------|-------|
| File Internet Complaint | Easy | **0.85** | 5 |
| Compare Service Prices | Medium | **0.65** | 6 |
| Cancel Subscription | Hard | **0.45** | 5 |
| **Average** | - | **0.65** | - |

*Note: These are mock scores demonstrating the evaluation pipeline. Actual LLM-based inference scores will vary based on model capability and prompt engineering.*

---

## Docker Deployment

### Build and Run

```bash
# Build the Docker image
docker build -t autofix-openenv .

# Run the container
docker run -p 7860:7860 autofix-openenv

# Run baseline inference in container
docker run autofix-openenv python baseline_inference.py --mock
```

The server will start on `http://localhost:7860` with the following endpoints:
- `GET /` - Environment information
- `GET /health` - Health check
- `POST /reset?task_id=<id>` - Reset environment
- `POST /step` - Execute action
- `GET /state` - Get current state
- `GET /tasks` - List available tasks

---

## Hugging Face Spaces Deployment

### Method 1: Docker Space

1. Create a new HF Space with **Docker** template
2. Push the repository to your Space
3. Ensure `openenv` tag is added in Space metadata
4. The Space will automatically build and deploy

### Method 2: Manual Deployment

```bash
# Install HF Hub CLI
pip install huggingface_hub

# Login to Hugging Face
huggingface-cli login

# Create and push Space
hf repo create autofix-openenv --type space --space_sdk docker
git clone https://huggingface.co/spaces/<your-username>/autofix-openenv
cp -r * autofix-openenv/
cd autofix-openenv
git add .
git commit -m "Deploy AutoFix OpenEnv"
git push
```

### Space Configuration

Add this to your Space metadata:
```yaml
title: AutoFix OpenEnv
emoji: 🤖
colorFrom: purple
colorTo: blue
sdk: docker
pinned: false
tags:
  - openenv
  - agent
  - automation
```

---

## API Reference

### AutoFixEnvironment

#### `__init__(task_id: Optional[str] = None)`
Initialize the environment.

**Args:**
- `task_id`: Optional task ID to load. If None, use reset() to select.

---

#### `reset(task_id: Optional[str] = None) -> Observation`
Reset the environment and return the initial observation.

**Args:**
- `task_id`: Optional task ID to reset to.

**Returns:**
- Initial Observation for the task

---

#### `step(action: Action) -> Tuple[Observation, Reward, bool, dict]`
Execute an action and return (observation, reward, done, info).

**Args:**
- `action`: The action to execute

**Returns:**
- `observation`: New Observation after the action
- `reward`: Reward for the action
- `done`: Whether the episode is complete
- `info`: Additional information (task_id, step_count, final_score, etc.)

---

#### `state() -> EnvironmentState`
Return the current environment state.

**Returns:**
- EnvironmentState with current state information

---

## Development

### Project Structure

```
OpenEnv_HK/
├── src/
│   └── autofix_env/
│       ├── __init__.py           # Package initialization
│       ├── models.py             # Pydantic models (Action, Observation, Reward)
│       ├── environment.py        # Core environment implementation
│       ├── tasks.py              # Task definitions and graders
│       └── server.py             # FastAPI server for HF Spaces
├── baseline_inference.py         # Baseline inference script
├── requirements.txt              # Python dependencies
├── setup.py                      # Package setup
├── openenv.yaml                  # OpenEnv metadata
├── Dockerfile                    # Docker configuration
└── README.md                     # This file
```

### Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/
```

### Adding New Tasks

1. Define task configuration in `environment.py:_initialize_task_configs()`
2. Create a `TaskGrader` subclass in `tasks.py`
3. Add the grader to `TASK_GRADERS` dictionary
4. Add pages/content for the new task in `_initialize_pages()`

---

## License

MIT License - See LICENSE file for details

---

## Citation

If you use this environment in your research, please cite:

```bibtex
@misc{autofix_openenv_2026,
  title={AutoFix OpenEnv: An AI Agent Environment for Real-World Task Automation},
  author={AutoFix Team},
  year={2026},
  url={https://github.com/your-org/autofix-openenv}
}
```

---

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## Support

For issues and questions:
- Open an issue on GitHub
- Check existing documentation
- Review the OpenEnv specification

---

**Built with ❤️ for the AI agent research community**
