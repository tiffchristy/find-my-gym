"""
Utility functions for GymFinder app.
"""
import streamlit as st
from typing import Any


def handle_error(error: Exception, context: str = "", show_to_user: bool = True) -> None:
    """
    Handle errors with optional user notification.
    
    Args:
        error: The exception that occurred
        context: Additional context about where the error occurred
        show_to_user: Whether to show error to user via Streamlit
    """
    logger = logging.getLogger(__name__)
    error_msg = f"Error in {context}: {str(error)}" if context else str(error)
    logger.error(error_msg, exc_info=True)
    
    if show_to_user:
        st.error(f"❌ {error_msg}")


def safe_execute(func, *args, context: str = "", default_return: Any = None, **kwargs):
    """
    Safely execute a function with error handling.
    
    Args:
        func: Function to execute
        *args: Positional arguments for the function
        context: Context for error reporting
        default_return: Value to return if function fails
        **kwargs: Keyword arguments for the function
    
    Returns:
        Function result or default_return if error occurs
    """
    try:
        return func(*args, **kwargs)
    except Exception as e:
        handle_error(e, context)
        return default_return
