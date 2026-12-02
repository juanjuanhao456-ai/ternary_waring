"""Small case-level process-pool helper for diagnostic example scripts."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, TypeVar


CaseT = TypeVar("CaseT")
ResultT = TypeVar("ResultT")


def positive_worker_count(value: str) -> int:
    """Parse a strictly positive process count for example CLIs."""
    try:
        workers = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("workers must be a positive integer") from error
    if workers < 1:
        raise argparse.ArgumentTypeError("workers must be a positive integer")
    return workers


def run_case_tasks_in_order(
    cases: Sequence[CaseT],
    worker: Callable[[CaseT], ResultT],
    *,
    workers: int = 1,
    progress: Callable[[int, int, CaseT, ResultT], None] | None = None,
    executor_factory: Any = ProcessPoolExecutor,
    completion_iterator: Callable[[Iterable[object]], Iterable[object]] = as_completed,
) -> list[ResultT]:
    """Run one case per future and return results in input manifest order."""
    if workers < 1:
        raise ValueError("workers must be a positive integer")
    cases = list(cases)
    if workers == 1:
        results = []
        for completed, case in enumerate(cases, start=1):
            result = worker(case)
            results.append(result)
            if progress is not None:
                progress(completed, len(cases), case, result)
        return results

    ordered_results: list[ResultT | None] = [None] * len(cases)
    with executor_factory(max_workers=workers) as executor:
        submitted = {
            executor.submit(worker, case): (index, case)
            for index, case in enumerate(cases)
        }
        for completed, future in enumerate(
            completion_iterator(submitted), start=1
        ):
            index, case = submitted[future]
            result = future.result()
            ordered_results[index] = result
            if progress is not None:
                progress(completed, len(cases), case, result)

    if any(result is None for result in ordered_results):
        raise RuntimeError("case-level process pool returned incomplete results")
    return [result for result in ordered_results if result is not None]
