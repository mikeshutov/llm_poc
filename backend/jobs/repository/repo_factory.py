from functools import lru_cache

from jobs.repository.job_repository import JobRepository
from jobs.repository.job_result_repository import JobResultRepository


@lru_cache(maxsize=1)
def get_job_repo() -> JobRepository:
    return JobRepository()


@lru_cache(maxsize=1)
def get_job_result_repo() -> JobResultRepository:
    return JobResultRepository()
