"""
FastAPI server for AutoFix OpenEnv - Hugging Face Spaces deployment
Provides HTTP endpoints for interacting with the environment.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from autofix_env import AutoFixEnvironment, Action, Observation, Reward


# Global environment instance
env_instance: Optional[AutoFixEnvironment] = None


class StepRequest(BaseModel):
    """Request model for step endpoint."""
    action_type: str
    target: Optional[str] = None
    text: Optional[str] = None
    parameters: dict = {}
    metadata: dict = {}


class StepResponse(BaseModel):
    """Response model for step endpoint."""
    observation: dict
    reward: dict
    done: bool
    info: dict


class ResetResponse(BaseModel):
    """Response model for reset endpoint."""
    observation: dict


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager to initialize the environment."""
    global env_instance
    env_instance = AutoFixEnvironment()
    yield
    env_instance = None


app = FastAPI(
    title="AutoFix OpenEnv",
    description="AI-powered autonomous agent environment for solving real-world friction tasks",
    version="0.1.0",
    lifespan=lifespan
)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/")
async def root():
    """Root endpoint with environment information."""
    return {
        "name": "AutoFix OpenEnv",
        "version": "0.1.0",
        "description": "AI-powered autonomous agent environment",
        "tasks": [
            {"id": "file_internet_complaint", "difficulty": "easy"},
            {"id": "compare_service_prices", "difficulty": "medium"},
            {"id": "cancel_subscription", "difficulty": "hard"}
        ]
    }


@app.post("/reset", response_model=ResetResponse)
async def reset(task_id: Optional[str] = None):
    """
    Reset the environment and return initial observation.
    
    Args:
        task_id: Optional task ID to reset to
    """
    global env_instance
    if env_instance is None:
        raise HTTPException(status_code=503, detail="Environment not initialized")
    
    try:
        observation = env_instance.reset(task_id=task_id)
        return ResetResponse(
            observation=observation.model_dump()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reset failed: {str(e)}")


@app.post("/step", response_model=StepResponse)
async def step(request: StepRequest):
    """
    Execute an action and return (observation, reward, done, info).
    
    Args:
        request: Action to execute
    """
    global env_instance
    if env_instance is None:
        raise HTTPException(status_code=503, detail="Environment not initialized")
    
    try:
        action = Action(
            action_type=request.action_type,
            target=request.target,
            text=request.text,
            parameters=request.parameters,
            metadata=request.metadata
        )
        
        observation, reward, done, info = env_instance.step(action)
        
        return StepResponse(
            observation=observation.model_dump(),
            reward=reward.model_dump(),
            done=done,
            info=info
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Step failed: {str(e)}")


@app.get("/state")
async def get_state():
    """Get the current environment state."""
    global env_instance
    if env_instance is None:
        raise HTTPException(status_code=503, detail="Environment not initialized")
    
    try:
        state = env_instance.state()
        return state.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Get state failed: {str(e)}")


@app.get("/tasks")
async def list_tasks():
    """List available tasks."""
    return {
        "tasks": [
            {
                "id": "file_internet_complaint",
                "name": "File Internet Complaint",
                "difficulty": "easy",
                "description": "File a complaint about slow internet speeds with your ISP"
            },
            {
                "id": "compare_service_prices",
                "name": "Compare Service Prices",
                "difficulty": "medium",
                "description": "Compare internet service providers and identify the best value option"
            },
            {
                "id": "cancel_subscription",
                "name": "Cancel Subscription",
                "difficulty": "hard",
                "description": "Cancel a streaming service subscription, handling retention offers"
            }
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
