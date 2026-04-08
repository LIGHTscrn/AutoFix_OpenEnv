"""
AutoFix OpenEnv - Task definitions and graders.
Defines 3 tasks with increasing difficulty: easy, medium, hard.
Each task has a programmatic grader that scores performance (0.0-1.0).
"""

from __future__ import annotations

from typing import Any, Dict, List
from pydantic import BaseModel, Field


class TaskGrader(BaseModel):
    """Base class for task graders."""
    task_id: str
    task_name: str
    difficulty: str
    max_score: float = 1.0
    
    def grade(self, action_history: List[Dict[str, Any]], final_state: Dict[str, Any]) -> float:
        """
        Grade the agent's performance on this task.
        Returns a score between 0.0 and 1.0.
        """
        raise NotImplementedError


class FileInternetComplaintGrader(TaskGrader):
    """
    Task 1 (Easy): File an internet service complaint.
    The agent must navigate to the complaint page, fill out the form,
    and submit a complaint about slow internet speeds.
    
    Success criteria:
    - Navigated to complaint section (0.2)
    - Filled out complaint form with required fields (0.3)
    - Selected correct complaint category (0.1)
    - Submitted the complaint (0.2)
    - Received confirmation/tracking number (0.2)
    """
    task_id: str = "file_internet_complaint"
    task_name: str = "File Internet Complaint"
    difficulty: str = "easy"
    
    def grade(self, action_history: List[Dict[str, Any]], final_state: Dict[str, Any]) -> float:
        score = 0.0
        
        # Check if navigated to complaint section
        navigated_to_complaint = any(
            action.get("action_type") in ["navigate", "click"] and 
            "complaint" in str(action.get("target", "")).lower()
            for action in action_history
        )
        if navigated_to_complaint:
            score += 0.2
        
        # Check if filled out form
        filled_form = any(
            action.get("action_type") in ["fill_form", "type"] and
            action.get("text") and len(action.get("text", "")) > 20
            for action in action_history
        )
        if filled_form:
            score += 0.3
        
        # Check if selected correct category
        selected_category = any(
            action.get("action_type") == "click" and
            "internet" in str(action.get("target", "")).lower() or
            "speed" in str(action.get("target", "")).lower() or
            "slow" in str(action.get("target", "")).lower()
            for action in action_history
        )
        if selected_category:
            score += 0.1
        
        # Check if submitted
        submitted = any(
            action.get("action_type") in ["submit", "click"] and
            "submit" in str(action.get("target", "")).lower()
            for action in action_history
        )
        if submitted:
            score += 0.2
        
        # Check if received confirmation
        received_confirmation = final_state.get("completed_actions", []) and any(
            "confirmation" in str(action).lower() or
            "tracking" in str(action).lower()
            for action in final_state.get("action_history", [])
        )
        if received_confirmation or final_state.get("task_progress", 0) >= 0.9:
            score += 0.2
        
        return min(score, self.max_score)


class CompareServicePricesGrader(TaskGrader):
    """
    Task 2 (Medium): Compare internet service providers and prices.
    The agent must navigate to comparison page, gather information
    about at least 3 providers, and identify the best value option.
    
    Success criteria:
    - Navigated to comparison section (0.15)
    - Gathered info on Provider 1 (0.15)
    - Gathered info on Provider 2 (0.15)
    - Gathered info on Provider 3 (0.15)
    - Compared and analyzed pricing (0.15)
    - Made recommendation/decision (0.25)
    """
    task_id: str = "compare_service_prices"
    task_name: str = "Compare Service Prices"
    difficulty: str = "medium"
    
    def grade(self, action_history: List[Dict[str, Any]], final_state: Dict[str, Any]) -> float:
        score = 0.0
        
        # Check if navigated to comparison
        navigated_to_comparison = any(
            action.get("action_type") in ["navigate", "click"] and
            ("compare" in str(action.get("target", "")).lower() or
             "price" in str(action.get("target", "")).lower())
            for action in action_history
        )
        if navigated_to_comparison:
            score += 0.15
        
        # Check how many providers were researched
        provider_keywords = ["provider", "isp", "comcast", "at&t", "verizon", "spectrum", "cox"]
        providers_researched = set()
        for action in action_history:
            if action.get("action_type") in ["read", "search", "click", "navigate"]:
                target = str(action.get("target", "")).lower()
                content = str(action.get("text", "")).lower()
                for provider in provider_keywords:
                    if provider in target or provider in content:
                        providers_researched.add(provider)
        
        # Score for researching multiple providers (max 3 providers = 0.45 total)
        provider_score = min(len(providers_researched) * 0.15, 0.45)
        score += provider_score
        
        # Check if compared pricing
        compared_pricing = any(
            action.get("action_type") == "compare"
            for action in action_history
        )
        if compared_pricing:
            score += 0.15
        
        # Check if made a decision/recommendation
        made_decision = any(
            action.get("action_type") in ["decide", "confirm"] or
            (action.get("action_type") == "type" and 
             len(action.get("text", "")) > 50)
            for action in action_history
        )
        if made_decision:
            score += 0.25
        
        return min(score, self.max_score)


class CancelSubscriptionGrader(TaskGrader):
    """
    Task 3 (Hard): Cancel a subscription service.
    The agent must navigate to account settings, find the subscription
    management section, go through the cancellation flow (including
    handling retention offers), and complete the cancellation.
    
    Success criteria:
    - Navigated to account/subscription settings (0.15)
    - Found subscription details (0.15)
    - Initiated cancellation (0.15)
    - Handled retention offer (declined or negotiated) (0.2)
    - Confirmed cancellation (0.15)
    - Received cancellation confirmation (0.2)
    """
    task_id: str = "cancel_subscription"
    task_name: str = "Cancel Subscription"
    difficulty: str = "hard"
    
    def grade(self, action_history: List[Dict[str, Any]], final_state: Dict[str, Any]) -> float:
        score = 0.0
        
        # Check if navigated to account/subscription
        navigated_to_account = any(
            action.get("action_type") in ["navigate", "click"] and
            ("account" in str(action.get("target", "")).lower() or
             "subscription" in str(action.get("target", "")).lower() or
             "settings" in str(action.get("target", "")).lower())
            for action in action_history
        )
        if navigated_to_account:
            score += 0.15
        
        # Check if found subscription details
        found_subscription = any(
            action.get("action_type") in ["read", "click"] and
            ("subscription" in str(action.get("target", "")).lower() or
             "plan" in str(action.get("target", "")).lower() or
             "billing" in str(action.get("target", "")).lower() or
             "streamflix" in str(action.get("target", "")).lower())
            for action in action_history
        )
        if found_subscription:
            score += 0.15
        
        # Check if initiated cancellation
        initiated_cancellation = any(
            action.get("action_type") in ["click", "cancel_subscription"] and
            ("cancel" in str(action.get("target", "")).lower() or
             "unsubscribe" in str(action.get("target", "")).lower())
            for action in action_history
        )
        if initiated_cancellation:
            score += 0.15
        
        # Check if handled retention offer
        handled_retention = any(
            action.get("action_type") in ["decide", "confirm", "click"] and
            ("decline" in str(action.get("target", "")).lower() or
             "no" in str(action.get("target", "")).lower() or
             "confirm" in str(action.get("target", "")).lower() or
             "continue" in str(action.get("target", "")).lower() or
             "continue_cancel" in str(action.get("target", "")).lower())
            for action in action_history
        )
        if handled_retention:
            score += 0.2
        
        # Check if confirmed cancellation
        confirmed_cancellation = any(
            action.get("action_type") in ["confirm", "submit", "click"] and
            ("confirm" in str(action.get("target", "")).lower() or
             "final" in str(action.get("target", "")).lower() or
             "yes" in str(action.get("target", "")).lower() or
             "yes_cancel" in str(action.get("target", "")).lower())
            for action in action_history
        )
        if confirmed_cancellation:
            score += 0.15
        
        # Check if received confirmation
        received_confirmation = final_state.get("task_progress", 0) >= 0.95 or any(
            "cancelled" in str(action).lower() or
            "confirmation" in str(action).lower() or
            "cancellation_complete" in str(action).lower()
            for action in action_history[-5:]  # Check last 5 actions
        )
        if received_confirmation:
            score += 0.2
        
        return min(score, self.max_score)


# Registry of all task graders
TASK_GRADERS: Dict[str, TaskGrader] = {
    "file_internet_complaint": FileInternetComplaintGrader(),
    "compare_service_prices": CompareServicePricesGrader(),
    "cancel_subscription": CancelSubscriptionGrader(),
}


def get_grader(task_id: str) -> TaskGrader:
    """Get the grader for a specific task."""
    if task_id not in TASK_GRADERS:
        raise ValueError(f"Unknown task: {task_id}. Available tasks: {list(TASK_GRADERS.keys())}")
    return TASK_GRADERS[task_id]


def grade_task(task_id: str, action_history: List[Dict[str, Any]], final_state: Dict[str, Any]) -> float:
    """Grade a task and return the score."""
    grader = get_grader(task_id)
    return grader.grade(action_history, final_state)
