"""Errors whose text is written for the caller of a tool."""


class RequestError(ValueError):
    """The request can be corrected by the caller.

    The MCP server forwards these messages verbatim and hides all others. Never
    include a storage path, credential or the existence of an out-of-scope source.
    """


class FrameIndexError(RequestError, IndexError):
    """A display index lies outside the recording."""
