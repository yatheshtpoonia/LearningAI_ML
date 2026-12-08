import time
from functools import wraps

# Decorator
def time_execution(func):

    @wraps(func)
    def wrapper(*args, **kwargs):

        start_time = time.perf_counter()

        try:
            result = func(*args, **kwargs)
        finally:
            end_time = time.perf_counter()
            execution_time = end_time - start_time

            print(
                f"{func.__name__} executed in "
                f"{execution_time:.8f} seconds"
            )

        return result

    return wrapper