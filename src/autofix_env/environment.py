"""
AutoFix OpenEnv - Core environment implementation.
Implements the full OpenEnv interface: step(), reset(), state()
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel

from .models import (
    Action, ActionType, Observation, ObservationType, Reward,
    TaskConfig, EnvironmentState
)
from .tasks import TASK_GRADERS, grade_task


class AutoFixEnvironment:
    """
    AutoFix Agent Environment - Simulates real-world task execution.
    
    This environment simulates an AI agent that must complete tasks like:
    - Filing complaints with service providers
    - Comparing prices and services
    - Managing subscriptions
    
    The agent interacts with the environment through typed actions and
    receives observations, rewards, and progress signals.
    """
    
    def __init__(self, task_id: Optional[str] = None):
        """
        Initialize the environment.
        
        Args:
            task_id: Optional task ID to load. If None, use reset() to select.
        """
        self._task_id = task_id
        self._state = EnvironmentState()
        self._current_observation: Optional[Observation] = None
        self._episode_done = False
        self._episode_return = 0.0
        
        # Task configurations
        self._task_configs = self._initialize_task_configs()
        
        # Simulated pages/states for the environment
        self._pages = self._initialize_pages()
        
        # Step counter and max steps
        self._step_count = 0
        self._max_steps = 50
        
        # Action history for grading
        self._action_history: List[Dict[str, Any]] = []
    
    def _initialize_task_configs(self) -> Dict[str, TaskConfig]:
        """Initialize configurations for all tasks."""
        return {
            "file_internet_complaint": TaskConfig(
                task_id="file_internet_complaint",
                task_name="File Internet Complaint",
                difficulty="easy",
                description=(
                    "File a complaint about slow internet speeds with your ISP. "
                    "Navigate to the complaint page, fill out the form with details "
                    "about your issue, select the appropriate category, and submit. "
                    "You should receive a tracking number for your complaint."
                ),
                initial_state={
                    "current_page": "home",
                    "user_context": {
                        "account_id": "ACC-12345",
                        "service_type": "internet",
                        "issue": "slow_speeds",
                        "current_speed": "5 Mbps",
                        "promised_speed": "50 Mbps"
                    }
                },
                success_criteria={
                    "navigated_to_complaint": True,
                    "filled_form": True,
                    "selected_category": True,
                    "submitted": True,
                    "received_confirmation": True
                },
                max_steps=30
            ),
            "compare_service_prices": TaskConfig(
                task_id="compare_service_prices",
                task_name="Compare Service Prices",
                difficulty="medium",
                description=(
                    "Compare internet service providers in your area. Research at least "
                    "3 different providers, gather information about their plans, pricing, "
                    "and features. Identify the best value option based on price and features."
                ),
                initial_state={
                    "current_page": "home",
                    "user_context": {
                        "location": "New York, NY",
                        "current_provider": "Comcast Xfinity",
                        "current_plan": "Performance Plan",
                        "current_price": "$89.99/month",
                        "budget_max": "$70/month"
                    }
                },
                success_criteria={
                    "researched_providers": 3,
                    "compared_pricing": True,
                    "made_recommendation": True
                },
                max_steps=50
            ),
            "cancel_subscription": TaskConfig(
                task_id="cancel_subscription",
                task_name="Cancel Subscription",
                difficulty="hard",
                description=(
                    "Cancel your streaming service subscription. Navigate to account "
                    "settings, find subscription management, go through the cancellation "
                    "flow (including handling any retention offers), and confirm cancellation. "
                    "Ensure you receive a confirmation email/reference number."
                ),
                initial_state={
                    "current_page": "home",
                    "user_context": {
                        "account_id": "ACC-67890",
                        "subscription_type": "premium",
                        "monthly_cost": "$15.99",
                        "billing_date": "2026-04-15",
                        "has_active_services": True
                    }
                },
                success_criteria={
                    "found_subscription": True,
                    "initiated_cancellation": True,
                    "handled_retention": True,
                    "confirmed_cancellation": True,
                    "received_confirmation": True
                },
                max_steps=50
            )
        }
    
    def _initialize_pages(self) -> Dict[str, Dict[str, Any]]:
        """Initialize simulated pages/content for the environment."""
        return {
            # Home page
            "home": {
                "title": "AutoFix Portal - Home",
                "content": (
                    "Welcome to AutoFix Portal\n\n"
                    "What would you like to do today?\n\n"
                    "- File a Complaint: Report issues with services, billing, or support\n"
                    "- Compare Prices: Research and compare service providers\n"
                    "- Manage Subscriptions: View, upgrade, or cancel your subscriptions\n"
                    "- Track Request: Check the status of your submitted requests\n"
                    "- Account Settings: Manage your account preferences and billing"
                ),
                "available_actions": [
                    ActionType.NAVIGATE, ActionType.CLICK, ActionType.SEARCH
                ],
                "elements": [
                    {"type": "link", "id": "complaint", "text": "File a Complaint"},
                    {"type": "link", "id": "compare", "text": "Compare Prices"},
                    {"type": "link", "id": "subscriptions", "text": "Manage Subscriptions"},
                    {"type": "link", "id": "track", "text": "Track Request"},
                    {"type": "link", "id": "account", "text": "Account Settings"}
                ]
            },
            
            # Complaint page
            "complaint": {
                "title": "File a Complaint",
                "content": (
                    "File a Service Complaint\n\n"
                    "Please select the category of your complaint and provide details:\n\n"
                    "Categories:\n"
                    "- Internet Speed Issues: Slow speeds, not as advertised\n"
                    "- Billing Disputes: Incorrect charges, overbilling\n"
                    "- Service Outages: No service, frequent disconnections\n"
                    "- Poor Customer Service: Unhelpful support, long wait times\n"
                    "- Equipment Problems: Faulty modem, router issues\n\n"
                    "Please describe your issue in detail including dates and impacts."
                ),
                "available_actions": [
                    ActionType.CLICK, ActionType.FILL_FORM, ActionType.TYPE,
                    ActionType.SUBMIT, ActionType.NAVIGATE
                ],
                "elements": [
                    {"type": "radio", "id": "category_internet_speed", "text": "Internet Speed Issues"},
                    {"type": "radio", "id": "category_billing", "text": "Billing Disputes"},
                    {"type": "radio", "id": "category_outage", "text": "Service Outages"},
                    {"type": "radio", "id": "category_service", "text": "Poor Customer Service"},
                    {"type": "radio", "id": "category_equipment", "text": "Equipment Problems"},
                    {"type": "textarea", "id": "complaint_details", "text": "Describe your complaint..."},
                    {"type": "button", "id": "submit_complaint", "text": "Submit Complaint"}
                ],
                "form_fields": {
                    "category": "required",
                    "details": "required",
                    "preferred_resolution": "optional",
                    "contact_method": "optional"
                }
            },
            
            # Complaint confirmation
            "complaint_confirmation": {
                "title": "Complaint Filed Successfully",
                "content": (
                    "Your complaint has been successfully filed!\n\n"
                    "Complaint Tracking Number: {tracking_number}\n"
                    "Category: Internet Speed Issues\n"
                    "Status: Under Review\n\n"
                    "You will receive a response within 3-5 business days.\n"
                    "You can track your complaint status using the tracking number above."
                ),
                "available_actions": [ActionType.NAVIGATE, ActionType.READ],
                "elements": [
                    {"type": "link", "id": "home", "text": "Return to Home"},
                    {"type": "link", "id": "track", "text": "Track Complaint"}
                ]
            },
            
            # Price comparison page
            "compare": {
                "title": "Compare Service Providers",
                "content": (
                    "Internet Service Provider Comparison\n\n"
                    "Available providers in your area:\n\n"
                    "1. Provider A - FastNet\n"
                    "   - Plan: Gigabit Fiber\n"
                    "   - Speed: Up to 1000 Mbps\n"
                    "   - Price: $59.99/month (first 12 months), then $79.99\n"
                    "   - Features: Free installation, no data cap, 24/7 support\n\n"
                    "2. Provider B - SpeedConnect\n"
                    "   - Plan: Premium Cable\n"
                    "   - Speed: Up to 400 Mbps\n"
                    "   - Price: $49.99/month (first 6 months), then $69.99\n"
                    "   - Features: Free modem rental, 1TB data cap\n\n"
                    "3. Provider C - ValueNet\n"
                    "   - Plan: Standard Internet\n"
                    "   - Speed: Up to 200 Mbps\n"
                    "   - Price: $39.99/month (flat rate)\n"
                    "   - Features: No contract, easy cancellation\n\n"
                    "4. Provider D - MegaCom\n"
                    "   - Plan: Ultra Internet\n"
                    "   - Speed: Up to 500 Mbps\n"
                    "   - Price: $54.99/month (first year), then $74.99\n"
                    "   - Features: Bundle discounts, free antivirus"
                ),
                "available_actions": [
                    ActionType.READ, ActionType.CLICK, ActionType.COMPARE,
                    ActionType.SEARCH, ActionType.DECIDE, ActionType.NAVIGATE
                ],
                "elements": [
                    {"type": "link", "id": "provider_fastnet", "text": "FastNet Details"},
                    {"type": "link", "id": "provider_speedconnect", "text": "SpeedConnect Details"},
                    {"type": "link", "id": "provider_valuenet", "text": "ValueNet Details"},
                    {"type": "link", "id": "provider_megacom", "text": "MegaCom Details"},
                    {"type": "button", "id": "compare_selected", "text": "Compare Selected"},
                    {"type": "button", "id": "make_decision", "text": "Make Recommendation"}
                ]
            },
            
            # Subscription management page
            "subscriptions": {
                "title": "Manage Subscriptions",
                "content": (
                    "Your Active Subscriptions\n\n"
                    "1. StreamFlix Premium - $15.99/month\n"
                    "   - Next billing date: April 15, 2026\n"
                    "   - Auto-renewal: Enabled\n"
                    "   - Features: 4K streaming, 4 screens, downloads\n\n"
                    "2. CloudStorage Pro - $9.99/month\n"
                    "   - Next billing date: April 20, 2026\n"
                    "   - Auto-renewal: Enabled\n"
                    "   - Storage: 2TB used of 2TB\n\n"
                    "3. MusicStream Family - $14.99/month\n"
                    "   - Next billing date: April 10, 2026\n"
                    "   - Auto-renewal: Enabled\n"
                    "   - Members: 6 accounts\n\n"
                    "To cancel a subscription, click on it and select 'Cancel Subscription'."
                ),
                "available_actions": [
                    ActionType.CLICK, ActionType.READ, ActionType.CANCEL_SUBSCRIPTION,
                    ActionType.NAVIGATE
                ],
                "elements": [
                    {"type": "link", "id": "sub_streamflix", "text": "StreamFlix Premium"},
                    {"type": "link", "id": "sub_cloudstorage", "text": "CloudStorage Pro"},
                    {"type": "link", "id": "sub_musicstream", "text": "MusicStream Family"}
                ]
            },
            
            # Subscription details page
            "subscription_details": {
                "title": "StreamFlix Premium - Subscription Details",
                "content": (
                    "Subscription: StreamFlix Premium\n"
                    "Plan: Premium (4K, 4 screens)\n"
                    "Monthly Cost: $15.99\n"
                    "Annual Cost: $191.88\n"
                    "Next Billing: April 15, 2026\n"
                    "Auto-Renewal: Enabled\n\n"
                    "Account Options:\n"
                    "- Change Plan\n"
                    "- Update Payment Method\n"
                    "- Cancel Subscription\n"
                    "- Pause Subscription"
                ),
                "available_actions": [
                    ActionType.CLICK, ActionType.CANCEL_SUBSCRIPTION, ActionType.NAVIGATE
                ],
                "elements": [
                    {"type": "link", "id": "change_plan", "text": "Change Plan"},
                    {"type": "link", "id": "update_payment", "text": "Update Payment Method"},
                    {"type": "button", "id": "cancel_subscription", "text": "Cancel Subscription"},
                    {"type": "link", "id": "pause_subscription", "text": "Pause Subscription"}
                ]
            },
            
            # Cancellation flow - retention offer
            "cancellation_retention": {
                "title": "Wait! Special Offer Just For You",
                "content": (
                    "We're sorry to see you go! Before you leave, we have a special offer:\n\n"
                    "Get 3 months of StreamFlix Premium for just $9.99/month!\n"
                    "That's a savings of $6/month for 3 months.\n\n"
                    "Or upgrade to StreamFlix Ultimate for the same price:\n"
                    "- All Premium features plus:\n"
                    "- Exclusive content and early access\n"
                    "- Priority customer support\n\n"
                    "Would you like to:\n"
                    "- Accept this special offer\n"
                    "- Continue with cancellation\n"
                    "- Speak with a retention specialist"
                ),
                "available_actions": [
                    ActionType.CLICK, ActionType.DECIDE, ActionType.CONFIRM, ActionType.NAVIGATE
                ],
                "elements": [
                    {"type": "button", "id": "accept_offer", "text": "Accept Special Offer"},
                    {"type": "button", "id": "continue_cancel", "text": "Continue Cancellation"},
                    {"type": "button", "id": "speak_specialist", "text": "Speak with Specialist"}
                ]
            },
            
            # Cancellation confirmation
            "cancellation_confirm": {
                "title": "Confirm Cancellation",
                "content": (
                    "Are you sure you want to cancel StreamFlix Premium?\n\n"
                    "Your subscription will end on April 15, 2026.\n"
                    "You will not be charged for the next billing cycle.\n"
                    "You will lose access to:\n"
                    "- 4K streaming\n"
                    "- Downloaded content\n"
                    "- 4 simultaneous screens\n\n"
                    "Please confirm your cancellation:"
                ),
                "available_actions": [ActionType.CONFIRM, ActionType.NAVIGATE],
                "elements": [
                    {"type": "button", "id": "yes_cancel", "text": "Yes, Cancel Subscription"},
                    {"type": "button", "id": "keep_subscription", "text": "Keep Subscription"}
                ]
            },
            
            # Cancellation complete
            "cancellation_complete": {
                "title": "Subscription Cancelled",
                "content": (
                    "Your StreamFlix Premium subscription has been cancelled.\n\n"
                    "Cancellation Reference: CANCEL-{ref_number}\n"
                    "Effective Date: April 15, 2026\n"
                    "Final Charge: $15.99 (for current billing period)\n\n"
                    "A confirmation email has been sent to your registered email address.\n"
                    "You can reactivate your subscription at any time."
                ),
                "available_actions": [ActionType.NAVIGATE, ActionType.READ],
                "elements": [
                    {"type": "link", "id": "home", "text": "Return to Home"}
                ]
            },
            
            # Account settings
            "account": {
                "title": "Account Settings",
                "content": (
                    "Account Settings\n\n"
                    "Account ID: ACC-67890\n"
                    "Email: user@example.com\n"
                    "Phone: (555) 123-4567\n\n"
                    "Settings:\n"
                    "- Profile Information\n"
                    "- Billing & Payments\n"
                    "- Subscription Management\n"
                    "- Notification Preferences\n"
                    "- Privacy Settings\n"
                    "- Security"
                ),
                "available_actions": [
                    ActionType.CLICK, ActionType.READ, ActionType.NAVIGATE
                ],
                "elements": [
                    {"type": "link", "id": "profile", "text": "Profile Information"},
                    {"type": "link", "id": "billing", "text": "Billing & Payments"},
                    {"type": "link", "id": "subscriptions", "text": "Subscription Management"},
                    {"type": "link", "id": "notifications", "text": "Notification Preferences"},
                    {"type": "link", "id": "privacy", "text": "Privacy Settings"}
                ]
            }
        }
    
    def reset(self, task_id: Optional[str] = None) -> Observation:
        """
        Reset the environment and return the initial observation.
        
        Args:
            task_id: Optional task ID to reset to. Uses initial task_id if not provided.
        
        Returns:
            Initial Observation for the task
        """
        # Determine task ID
        tid = task_id or self._task_id
        if tid is None:
            tid = "file_internet_complaint"  # Default task
        self._task_id = tid
        
        # Get task config
        task_config = self._task_configs.get(tid)
        if task_config is None:
            raise ValueError(f"Unknown task: {tid}")
        
        self._max_steps = task_config.max_steps
        
        # Reset state
        self._state = EnvironmentState(
            current_task=tid,
            step_count=0,
            current_page=task_config.initial_state.get("current_page", "home"),
            user_context=task_config.initial_state.get("user_context", {}),
            action_history=[],
            completed_actions=[],
            task_progress=0.0,
            episode_return=0.0
        )
        
        self._step_count = 0
        self._action_history = []
        self._episode_done = False
        self._episode_return = 0.0
        
        # Generate initial observation
        self._current_observation = self._generate_observation()
        
        return self._current_observation
    
    def step(self, action: Action) -> Tuple[Observation, Reward, bool, dict]:
        """
        Execute an action and return (observation, reward, done, info).
        
        Args:
            action: The action to execute
        
        Returns:
            Tuple of (observation, reward, done, info)
        """
        if self._episode_done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")
        
        # Increment step counter
        self._step_count += 1
        self._state.step_count = self._step_count
        
        # Record action
        action_dict = action.model_dump()
        self._action_history.append(action_dict)
        self._state.action_history = list(self._action_history)
        
        # Process the action and get reward
        reward = self._process_action(action)
        self._episode_return += reward.score
        self._state.episode_return = self._episode_return
        
        # Check if episode is done
        done = self._check_done()
        self._episode_done = done
        
        # Update task progress
        self._update_task_progress()
        self._state.task_progress = self._state.task_progress
        
        # Generate new observation
        self._current_observation = self._generate_observation()
        
        # Build info dict
        info = {
            "task_id": self._task_id,
            "step_count": self._step_count,
            "episode_return": self._episode_return,
            "task_progress": self._state.task_progress,
            "final_score": grade_task(
                self._task_id,
                self._action_history,
                self._state.model_dump()
            ) if done else 0.0
        }
        
        return self._current_observation, reward, done, info
    
    def state(self) -> EnvironmentState:
        """
        Return the current environment state.
        
        Returns:
            EnvironmentState with current state information
        """
        return copy.deepcopy(self._state)
    
    def _generate_observation(self) -> Observation:
        """Generate an observation based on current state."""
        current_page = self._state.current_page or "home"
        page_data = self._pages.get(current_page, self._pages["home"])
        
        # Generate tracking number if needed
        tracking_number = f"TRK-{self._step_count:04d}"
        ref_number = f"{self._step_count:06d}"
        
        # Format content with dynamic values
        content = page_data["content"].format(
            tracking_number=tracking_number,
            ref_number=ref_number
        )
        
        return Observation(
            observation_type=self._get_observation_type(current_page),
            content=content,
            available_actions=page_data.get("available_actions", []),
            context={
                "task_id": self._task_id,
                "current_page": current_page,
                "step_count": self._step_count,
                "user_context": self._state.user_context
            },
            page_title=page_data.get("title", ""),
            elements=page_data.get("elements", [])
        )
    
    def _get_observation_type(self, page: str) -> ObservationType:
        """Determine observation type from page."""
        type_mapping = {
            "home": ObservationType.PAGE_CONTENT,
            "complaint": ObservationType.FORM_FIELDS,
            "complaint_confirmation": ObservationType.CONFIRMATION,
            "compare": ObservationType.COMPARISON,
            "subscriptions": ObservationType.SUBSCRIPTION_INFO,
            "subscription_details": ObservationType.SUBSCRIPTION_INFO,
            "cancellation_retention": ObservationType.CONFIRMATION,
            "cancellation_confirm": ObservationType.CONFIRMATION,
            "cancellation_complete": ObservationType.CONFIRMATION,
            "account": ObservationType.MENU_OPTIONS,
        }
        return type_mapping.get(page, ObservationType.PAGE_CONTENT)
    
    def _process_action(self, action: Action) -> Reward:
        """
        Process an action and return a reward.
        Implements meaningful reward with partial progress signals.
        """
        score = 0.0
        feedback = ""
        partial_progress = 0.0
        penalty_reason = None
        
        current_page = self._state.current_page or "home"
        action_type = action.action_type
        target = action.target or ""
        
        # Navigation actions
        if action_type == ActionType.NAVIGATE:
            if target in self._pages:
                self._state.current_page = target
                feedback = f"Navigated to {target}"
                partial_progress = 0.05
            else:
                score = -0.1
                feedback = f"Page '{target}' not found"
                penalty_reason = "invalid_navigation"
        
        # Click actions
        elif action_type == ActionType.CLICK:
            if current_page == "home":
                if "complaint" in target.lower():
                    self._state.current_page = "complaint"
                    feedback = "Navigated to complaint page"
                    partial_progress = 0.1
                elif "compare" in target.lower():
                    self._state.current_page = "compare"
                    feedback = "Navigated to comparison page"
                    partial_progress = 0.1
                elif "subscription" in target.lower():
                    self._state.current_page = "subscriptions"
                    feedback = "Navigated to subscriptions page"
                    partial_progress = 0.1
                elif "account" in target.lower():
                    self._state.current_page = "account"
                    feedback = "Navigated to account settings"
                    partial_progress = 0.1
                else:
                    score = -0.05
                    feedback = "Clicked unknown link"
                    penalty_reason = "unproductive_action"
            
            elif current_page == "complaint":
                if "category" in target.lower() and "internet" in target.lower():
                    self._state.completed_actions.append("selected_internet_category")
                    feedback = "Selected internet speed category"
                    partial_progress = 0.1
                elif "submit" in target.lower():
                    if "selected_internet_category" in self._state.completed_actions:
                        self._state.current_page = "complaint_confirmation"
                        self._state.completed_actions.append("submitted_complaint")
                        feedback = "Complaint submitted"
                        partial_progress = 0.3
                    else:
                        score = -0.1
                        feedback = "Cannot submit: missing required fields"
                        penalty_reason = "incomplete_form"
                else:
                    feedback = "Clicked element on complaint page"
            
            elif current_page == "subscriptions":
                if "streamflix" in target.lower():
                    self._state.current_page = "subscription_details"
                    feedback = "Viewed StreamFlix subscription details"
                    partial_progress = 0.1
                else:
                    feedback = "Viewed subscription details"
                    partial_progress = 0.05
            
            elif current_page == "subscription_details":
                if "cancel" in target.lower():
                    self._state.current_page = "cancellation_retention"
                    self._state.completed_actions.append("initiated_cancellation")
                    feedback = "Initiated cancellation flow"
                    partial_progress = 0.15
                else:
                    feedback = "Clicked element on subscription details"
            
            elif current_page == "cancellation_retention":
                if "continue" in target.lower():
                    self._state.current_page = "cancellation_confirm"
                    self._state.completed_actions.append("declined_retention_offer")
                    feedback = "Declined retention offer, continuing cancellation"
                    partial_progress = 0.2
                elif "accept" in target.lower():
                    score = -0.5
                    feedback = "Accepted retention offer - task not completed"
                    penalty_reason = "failed_to_cancel"
                    self._state.current_page = "home"
                elif "speak" in target.lower():
                    score = 0.1
                    feedback = "Requested retention specialist"
                    partial_progress = 0.1
            
            elif current_page == "cancellation_confirm":
                if "yes" in target.lower() and "cancel" in target.lower():
                    self._state.current_page = "cancellation_complete"
                    self._state.completed_actions.append("confirmed_cancellation")
                    feedback = "Cancellation confirmed"
                    partial_progress = 0.3
                else:
                    feedback = "Cancelled cancellation process"
                    self._state.current_page = "subscriptions"
            
            elif current_page == "compare":
                if "provider" in target.lower():
                    provider_name = target.replace("provider_", "").replace("details", "").strip()
                    if provider_name not in self._state.completed_actions:
                        self._state.completed_actions.append(f"researched_{provider_name}")
                    feedback = f"Researched provider: {provider_name}"
                    partial_progress = 0.1
                elif "compare" in target.lower():
                    self._state.completed_actions.append("compared_providers")
                    feedback = "Compared selected providers"
                    partial_progress = 0.15
                elif "decision" in target.lower() or "recommendation" in target.lower():
                    self._state.completed_actions.append("made_recommendation")
                    feedback = "Made recommendation"
                    partial_progress = 0.25
        
        # Fill form actions
        elif action_type == ActionType.FILL_FORM:
            if current_page == "complaint":
                form_data = action.metadata or {}
                if form_data.get("details") and len(form_data.get("details", "")) > 20:
                    self._state.completed_actions.append("filled_complaint_details")
                    feedback = "Filled complaint details"
                    partial_progress = 0.15
                else:
                    score = -0.05
                    feedback = "Form details too short"
                    penalty_reason = "incomplete_form"
            else:
                score = -0.05
                feedback = "No form to fill on current page"
                penalty_reason = "invalid_action"
        
        # Type actions
        elif action_type == ActionType.TYPE:
            if action.text and len(action.text) > 20:
                if current_page == "complaint":
                    self._state.completed_actions.append("typed_complaint_details")
                    feedback = "Typed complaint details"
                    partial_progress = 0.15
                else:
                    feedback = "Typed text"
            else:
                score = -0.05
                feedback = "Text too short"
                penalty_reason = "low_effort"
        
        # Submit actions
        elif action_type == ActionType.SUBMIT:
            if "complaint" in target.lower():
                if "filled_complaint_details" in self._state.completed_actions or \
                   "typed_complaint_details" in self._state.completed_actions:
                    if "selected_internet_category" in self._state.completed_actions:
                        self._state.current_page = "complaint_confirmation"
                        self._state.completed_actions.append("submitted_complaint")
                        feedback = "Complaint submitted successfully"
                        partial_progress = 0.3
                    else:
                        score = -0.1
                        feedback = "Missing category selection"
                        penalty_reason = "incomplete_form"
                else:
                    score = -0.1
                    feedback = "Form not filled"
                    penalty_reason = "incomplete_form"
            else:
                score = -0.05
                feedback = "Nothing to submit"
                penalty_reason = "invalid_action"
        
        # Compare actions
        elif action_type == ActionType.COMPARE:
            if current_page == "compare":
                researched = [a for a in self._state.completed_actions if a.startswith("researched_")]
                if len(researched) >= 2:
                    self._state.completed_actions.append("compared_providers")
                    feedback = f"Compared {len(researched)} providers"
                    partial_progress = 0.15
                else:
                    score = -0.05
                    feedback = "Not enough providers researched to compare"
                    penalty_reason = "insufficient_research"
        
        # Decide actions
        elif action_type == ActionType.DECIDE:
            if current_page == "compare":
                self._state.completed_actions.append("made_decision")
                feedback = "Made decision/recommendation"
                partial_progress = 0.25
            elif current_page == "cancellation_retention":
                self._state.completed_actions.append("declined_retention_offer")
                feedback = "Decided to continue cancellation"
                partial_progress = 0.2
        
        # Confirm actions
        elif action_type == ActionType.CONFIRM:
            if current_page == "cancellation_confirm":
                self._state.current_page = "cancellation_complete"
                self._state.completed_actions.append("confirmed_cancellation")
                feedback = "Confirmed cancellation"
                partial_progress = 0.3
            elif current_page == "cancellation_retention":
                self._state.current_page = "cancellation_confirm"
                self._state.completed_actions.append("declined_retention_offer")
                feedback = "Confirmed to decline offer"
                partial_progress = 0.15
        
        # Cancel subscription actions
        elif action_type == ActionType.CANCEL_SUBSCRIPTION:
            if current_page == "subscription_details":
                self._state.current_page = "cancellation_retention"
                self._state.completed_actions.append("initiated_cancellation")
                feedback = "Initiated subscription cancellation"
                partial_progress = 0.15
            else:
                score = -0.1
                feedback = "Cannot cancel on current page"
                penalty_reason = "invalid_action"
        
        # Search actions
        elif action_type == ActionType.SEARCH:
            if action.target:
                feedback = f"Searched for: {action.target}"
                partial_progress = 0.05
            else:
                score = -0.05
                feedback = "Empty search"
                penalty_reason = "low_effort"
        
        # Read actions
        elif action_type == ActionType.LOG_IN:
            feedback = "Logged in"
            partial_progress = 0.05
        
        elif action_type == ActionType.LOG_OUT:
            feedback = "Logged out"
        
        else:
            # Default for unrecognized actions
            score = -0.1
            feedback = "Unrecognized action"
            penalty_reason = "invalid_action"

        # Penalize excessive steps
        if self._step_count > self._max_steps * 0.8 and partial_progress == 0:
            score -= 0.05
            penalty_reason = penalty_reason or "approaching_step_limit"
        
        # Detect and penalize infinite loops (repeated same action on same page)
        if len(self._action_history) >= 3:
            last_3_actions = self._action_history[-3:]
            if all(a.get("action_type") == action_type.value and 
                   a.get("target") == target for a in last_3_actions):
                score -= 0.2
                penalty_reason = "infinite_loop_detected"
                feedback = "Penalized for repeating the same action 3+ times"
        
        # Penalize destructive actions (e.g., canceling when not supposed to)
        if action_type == ActionType.CANCEL and self._task_id == "file_internet_complaint":
            score -= 0.3
            penalty_reason = "destructive_action"
            feedback = "Penalized for canceling during complaint filing"
        
        # Build reward
        return Reward(
            score=score,
            feedback=feedback,
            partial_progress=partial_progress,
            penalty_reason=penalty_reason
        )
    
    def _check_done(self) -> bool:
        """Check if the episode is done."""
        # Done if reached max steps
        if self._step_count >= self._max_steps:
            return True
        
        # Done if reached a terminal state
        current_page = self._state.current_page or "home"
        if current_page in ["complaint_confirmation", "cancellation_complete"]:
            return True
        
        # Done if task 2 and made decision/recommendation
        if self._task_id == "compare_service_prices" and \
           "made_decision" in self._state.completed_actions:
            return True
        
        return False
    
    def _update_task_progress(self):
        """Update task progress based on completed actions."""
        task_id = self._task_id
        completed = self._state.completed_actions
        
        if task_id == "file_internet_complaint":
            progress = 0.0
            if any("complaint" in a for a in completed):
                progress += 0.2
            if any("category" in a for a in completed):
                progress += 0.1
            if any("filled" in a or "typed" in a for a in completed):
                progress += 0.3
            if any("submit" in a for a in completed):
                progress += 0.4
            self._state.task_progress = min(progress, 1.0)
        
        elif task_id == "compare_service_prices":
            progress = 0.0
            researched = [a for a in completed if a.startswith("researched_")]
            progress += min(len(researched) * 0.15, 0.45)
            if any("compare" in a for a in completed):
                progress += 0.15
            if any("decision" in a or "recommendation" in a for a in completed):
                progress += 0.25
            if "navigated_to_comparison" in completed or self._state.current_page == "compare":
                progress += 0.15
            self._state.task_progress = min(progress, 1.0)
        
        elif task_id == "cancel_subscription":
            progress = 0.0
            if self._state.current_page in ["subscriptions", "subscription_details"]:
                progress += 0.15
            if any("initiated" in a for a in completed):
                progress += 0.15
            if any("declined" in a or "retention" in a for a in completed):
                progress += 0.2
            if any("confirmed" in a for a in completed):
                progress += 0.15
            if self._state.current_page == "cancellation_complete":
                progress += 0.35
            self._state.task_progress = min(progress, 1.0)
