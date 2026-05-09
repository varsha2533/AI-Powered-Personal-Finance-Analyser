"""Tests for the monitoring utilities."""
import pytest
import time
import psutil
import numpy as np
from unittest.mock import patch, MagicMock

from app.utils.monitoring import (
    run_with_limits,
    ResourceLimitExceeded,
    get_process_memory_mb
)

def test_get_process_memory_mb():
    """Test that memory usage is returned as a positive number."""
    mem = get_process_memory_mb()
    assert isinstance(mem, float)
    assert mem > 0

def test_run_with_limits_success():
    """Test successful execution within limits."""
    def dummy_func(x, y):
        return x + y
    
    result = run_with_limits(
        dummy_func,
        args=(2, 3),
        max_memory_mb=1000,
        timeout_s=10
    )
    assert result == 5

def test_run_with_limits_memory_exceeded():
    """Test memory limit enforcement."""
    def memory_hog():
        # Allocate ~100MB of memory
        _ = [bytearray(1024 * 1024 * 100)]
        return "Success"
    
    with pytest.raises(ResourceLimitExceeded) as exc_info:
        run_with_limits(
            memory_hog,
            max_memory_mb=50,  # Set limit below what memory_hog will use
            timeout_s=10
        )
    
    assert "Memory limit exceeded" in str(exc_info.value)
    assert exc_info.value.resource_type == "memory"

def test_run_with_limits_timeout():
    """Test timeout enforcement."""
    def slow_func():
        time.sleep(2)  # Sleep for 2 seconds
        return "Done"
    
    with pytest.raises(ResourceLimitExceeded) as exc_info:
        run_with_limits(
            slow_func,
            max_memory_mb=1000,
            timeout_s=0.5  # Short timeout (increased for reliability)
        )
    
    assert "timeout" in str(exc_info.value).lower()
    assert exc_info.value.resource_type == "time"

@patch('app.utils.monitoring.psutil.Process')
def test_get_process_memory_mb_psutil_error(mock_process):
    """Test fallback when psutil fails."""
    # Simulate psutil error
    mock_process.side_effect = Exception("psutil error")
    
    # Should still return a valid number (0.0 in this case)
    mem = get_process_memory_mb()
    assert isinstance(mem, float)
    assert mem == 0.0  # Should return 0.0 on error
