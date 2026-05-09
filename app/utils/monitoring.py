"""Memory and resource monitoring utilities."""
import os
import time
import signal
import logging
import platform
import psutil
from functools import wraps
from typing import Any, Callable, Tuple, Dict, Optional

logger = logging.getLogger(__name__)
IS_MACOS = platform.system() == 'Darwin'

class ResourceLimitExceeded(Exception):
    """Raised when a resource limit is exceeded."""
    def __init__(self, message: str, resource_type: str, limit: Any, used: Any):
        super().__init__(message)
        self.resource_type = resource_type
        self.limit = limit
        self.used = used

def get_process_memory_mb() -> float:
    """Get current process RSS memory usage in MB."""
    try:
        process = psutil.Process()
        return process.memory_info().rss / (1024 * 1024)  # bytes to MB
    except Exception as e:
        logger.warning(f"Failed to get process memory: {e}")
        return 0.0  # Fallback value

def run_with_limits(
    func: Callable,
    args: tuple = (),
    kwargs: Optional[dict] = None,
    max_memory_mb: Optional[float] = None,
    timeout_s: Optional[float] = None,
) -> Any:
    """
    Run a function with memory and time limits.
    
    Args:
        func: Function to execute
        args: Positional arguments to pass to func
        kwargs: Keyword arguments to pass to func
        max_memory_mb: Maximum allowed memory in MB
        timeout_s: Maximum allowed time in seconds
        
    Returns:
        The result of func(*args, **kwargs)
        
    Raises:
        ResourceLimitExceeded: If memory or time limits are exceeded
    """
    kwargs = kwargs or {}
    start_mem = get_process_memory_mb()
    start_time = time.time()
    
    if timeout_s is not None and not IS_MACOS:
        # Use SIGALRM for timeout on non-macOS systems
        def handler(signum, frame):
            raise TimeoutError(f"Function timed out after {timeout_s} seconds")
        
        original_handler = signal.signal(signal.SIGALRM, handler)
        signal.alarm(int(timeout_s))
    
    try:
        # Execute the function
        if timeout_s is not None and IS_MACOS:
            # On macOS, use a simple timeout that checks elapsed time
            def timeout_wrapper():
                return func(*args, **kwargs)
                
            result = _run_with_timer(timeout_wrapper, timeout_s)
        else:
            result = func(*args, **kwargs)
            
        execution_time = time.time() - start_time
        
        # Check memory after execution
        end_mem = get_process_memory_mb()
        mem_used = end_mem - start_mem
        
        logger.debug(
            f"Function {func.__name__} completed in {execution_time:.2f}s, "
            f"memory used: {mem_used:.2f}MB"
        )
        
        # Verify memory limits
        if max_memory_mb is not None and mem_used > max_memory_mb:
            raise ResourceLimitExceeded(
                f"Memory limit exceeded: {mem_used:.2f}MB > {max_memory_mb}MB",
                resource_type="memory",
                limit=max_memory_mb,
                used=mem_used
            )
            
        return result
        
    except TimeoutError as e:
        raise ResourceLimitExceeded(
            f"Timeout after {timeout_s}s",
            resource_type="time",
            limit=timeout_s,
            used=timeout_s
        ) from e
        
    finally:
        # Clean up signal handler if we set one
        if timeout_s is not None and not IS_MACOS:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, original_handler)

def _run_with_timer(func, timeout_s):
    """Run a function with a timeout using a simple timer (for macOS)."""
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
    
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(func)
        try:
            return future.result(timeout=timeout_s)
        except FutureTimeout:
            raise TimeoutError(f"Function timed out after {timeout_s} seconds")

def with_limits(max_memory_mb: Optional[float] = None, timeout_s: Optional[float] = None):
    """Decorator version of run_with_limits."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            return run_with_limits(
                func, 
                args=args, 
                kwargs=kwargs, 
                max_memory_mb=max_memory_mb, 
                timeout_s=timeout_s
            )
        return wrapper
    return decorator
