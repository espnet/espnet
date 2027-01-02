"""Core Atlas runtime components."""


class AtlasError(Exception):
    """Base class for Atlas CLI errors, raised for invalid input or study state."""


class InvalidAgentResponseError(AtlasError):
    """A coding agent's structured output stayed invalid after bounded repair."""


class SubmissionCancelledError(AtlasError):
    """A queued submission was stopped before the agent was invoked."""


class SubmissionFailedError(AtlasError):
    """The submission agent could not submit a job (after the agent's own retries)."""
