"""
AutoFix OpenEnv - Typed models for Observation, Action, and Reward.
Implements the OpenEnv specification with Pydantic models.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ActionType(str, Enum):
    """Available action types the agent can take."""
    NAVIGATE = "navigate"  # Navigate to a URL or page
    CLICK = "click"  # Click an element
    TYPE = "type"  # Type text into a field
    SUBMIT = "submit"  # Submit a form
    READ = "read"  # Read current page content
    COMPARE = "compare"  # Compare multiple options
    DECIDE = "decide"  # Make a decision/choice
    CONFIRM = "confirm"  # Confirm an action
    CANCEL = "cancel"  # Cancel an action
    SEARCH = "search"  # Search for information
    FILL_FORM = "fill_form"  # Fill out a form with multiple fields
    LOG_IN = "log_in"  # Log into a service
    LOG_OUT = "log_out"  # Log out of a service
    FILE_COMPLAINT = "file_complaint"  # File a complaint/ticket
    TRACK_STATUS = "track_status"  # Track status of a request
    CANCEL_SUBSCRIPTION = "cancel_subscription"  # Cancel a subscription
    BOOK_SERVICE = "book_service"  # Book a service appointment


class Action(BaseModel):
    """
    Action model representing a single step the agent can take.
    """
    action_type: ActionType = Field(
        ...,
        description="The type of action to perform"
    )
    target: Optional[str] = Field(
        default=None,
        description="Target element, URL, or identifier to act upon"
    )
    text: Optional[str] = Field(
        default=None,
        description="Text to type or content to submit"
    )
    parameters: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Additional parameters for the action"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Action metadata (e.g., form fields, options)"
    )


class ObservationType(str, Enum):
    """Types of observations the environment can return."""
    PAGE_CONTENT = "page_content"  # Current page content
    FORM_FIELDS = "form_fields"  # Available form fields
    CONFIRMATION = "confirmation"  # Confirmation message
    ERROR = "error"  # Error message
    COMPARISON = "comparison"  # Comparison results
    STATUS = "status"  # Status update
    MENU_OPTIONS = "menu_options"  # Available menu options
    SEARCH_RESULTS = "search_results"  # Search results
    SUBSCRIPTION_INFO = "subscription_info"  # Subscription details


class Observation(BaseModel):
    """
    Observation model representing the current state visible to the agent.
    """
    observation_type: ObservationType = Field(
        ...,
        description="The type of observation"
    )
    content: str = Field(
        ...,
        description="The main content/text of the observation"
    )
    available_actions: List[ActionType] = Field(
        default_factory=list,
        description="List of actions available in the current state"
    )
    context: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Additional context information"
    )
    page_title: Optional[str] = Field(
        default=None,
        description="Current page or section title"
    )
    elements: Optional[List[Dict[str, Any]]] = Field(
        default_factory=list,
        description="Interactive elements available (buttons, fields, links)"
    )


class Reward(BaseModel):
    """
    Reward model providing feedback on agent actions.
    """
    score: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Reward score for this step (-1.0 to 1.0)"
    )
    feedback: str = Field(
        default="",
        description="Human-readable feedback about the action"
    )
    partial_progress: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="How much progress was made toward task completion (0.0 to 1.0)"
    )
    penalty_reason: Optional[str] = Field(
        default=None,
        description="Reason for any penalty applied"
    )


class TaskConfig(BaseModel):
    """Configuration for a single task."""
    task_id: str = Field(..., description="Unique task identifier")
    task_name: str = Field(..., description="Task display name")
    difficulty: str = Field(..., description="Task difficulty: easy, medium, hard")
    description: str = Field(..., description="Task description")
    initial_state: Dict[str, Any] = Field(
        default_factory=dict,
        description="Initial environment state for this task"
    )
    success_criteria: Dict[str, Any] = Field(
        default_factory=dict,
        description="Criteria for task completion"
    )
    max_steps: int = Field(
        default=50,
        description="Maximum steps allowed for this task"
    )


class EnvironmentState(BaseModel):
    """
    Complete environment state returned by state().
    """
    current_task: Optional[str] = Field(
        default=None,
        description="Current task ID"
    )
    step_count: int = Field(
        default=0,
        description="Number of steps taken in current episode"
    )
    current_page: Optional[str] = Field(
        default=None,
        description="Current page or section"
    )
    user_context: Dict[str, Any] = Field(
        default_factory=dict,
        description="Simulated user context (accounts, subscriptions, etc.)"
    )
    action_history: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="History of actions taken"
    )
    completed_actions: List[str] = Field(
        default_factory=list,
        description="List of completed/completed sub-actions"
    )
    task_progress: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Overall task completion progress (0.0 to 1.0)"
    )
    episode_return: float = Field(
        default=0.0,
        description="Cumulative reward for current episode"
    )
