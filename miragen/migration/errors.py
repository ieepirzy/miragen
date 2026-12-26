"""Why a step of a migration did not happen. The messages are for people and for
callers of the API; they name files and settings, never content."""


class MigrationError(Exception):
    pass


class CannotCarry(MigrationError):
    """This cannot move, or a bundle is not what it says it is."""
