"""Execution back-ends: run studies on this machine or on a remote GPU server over SSH."""

from iacstudio.executors.base import Executor, ExecutorProfile, RunHandle, load_profiles, save_profiles
from iacstudio.executors.local import LocalExecutor
from iacstudio.executors.ssh import SSHExecutor


def make_executor(profile: ExecutorProfile) -> Executor:
    if profile.kind == "ssh":
        return SSHExecutor(profile)
    return LocalExecutor(profile)


__all__ = ["Executor", "ExecutorProfile", "RunHandle", "LocalExecutor", "SSHExecutor", "make_executor", "load_profiles",
           "save_profiles"]
