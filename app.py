#!/usr/bin/env python3
"""
Hugging Face Spaces App - AutoFix OpenEnv
Provides a web interface and API for the AutoFix environment.
"""

import os
import json
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any, List, Tuple

from autofix_env import (
    AutoFixEnvironment,
    Action, ActionType,
    Observation, Reward,
    EnvironmentState,
    TASK_GRADERS,
    get_grader,
    grade_task
)

# Environment variables
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-3.5-turbo")
HF_TOKEN = os.getenv("HF_TOKEN", "")

app = FastAPI(title="AutoFix OpenEnv", version="0.1.0")

# Global environment instance
env_instance: Optional[AutoFixEnvironment] = None


class StepRequest(BaseModel):
    action_type: str
    target: Optional[str] = None
    text: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = {}
    metadata: Optional[Dict[str, Any]] = {}


class ResetRequest(BaseModel):
    task_id: Optional[str] = "file_internet_complaint"


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "AutoFix OpenEnv",
        "version": "0.1.0",
        "status": "running",
        "openenv": True,
        "tasks": list(TASK_GRADERS.keys())
    }


@app.get("/health")
async def health():
    """Health check endpoint - required for HF Space ping."""
    return {
        "status": "healthy",
        "openenv": True
    }


@app.post("/reset")
async def reset(req: ResetRequest):
    """Reset environment - required OpenEnv endpoint."""
    global env_instance
    try:
        env_instance = AutoFixEnvironment(task_id=req.task_id)
        obs = env_instance.reset()
        return {
            "status": "success",
            "observation": obs.model_dump()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/step")
async def step(req: StepRequest):
    """Step environment - required OpenEnv endpoint."""
    global env_instance
    if env_instance is None:
        raise HTTPException(status_code=400, detail="Environment not initialized. Call /reset first.")
    
    try:
        action = Action(
            action_type=req.action_type,
            target=req.target,
            text=req.text,
            parameters=req.parameters or {},
            metadata=req.metadata or {}
        )
        
        obs, reward, done, info = env_instance.step(action)
        
        return {
            "status": "success",
            "observation": obs.model_dump(),
            "reward": reward.model_dump(),
            "done": done,
            "info": info
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/state")
async def get_state():
    """Get environment state - required OpenEnv endpoint."""
    global env_instance
    if env_instance is None:
        raise HTTPException(status_code=400, detail="Environment not initialized. Call /reset first.")
    
    try:
        state = env_instance.state()
        return state.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tasks")
async def list_tasks():
    """List available tasks."""
    tasks = []
    for task_id, grader in TASK_GRADERS.items():
        tasks.append({
            "id": task_id,
            "name": grader.task_name,
            "difficulty": grader.difficulty
        })
    return {"tasks": tasks}


@app.post("/grade/{task_id}")
async def grade(task_id: str, action_history: List[Dict[str, Any]], state: Dict[str, Any]):
    """Grade a task."""
    try:
        score = grade_task(task_id, action_history, state)
        return {"task_id": task_id, "score": score}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
