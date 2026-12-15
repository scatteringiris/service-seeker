"""Abstract base class for multi-channel communication drivers."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from service_seeker.core.models import ChannelType

if TYPE_CHECKING:
    from service_seeker.core.session_manager import ManagedSession


class ChannelDriver(ABC):
    """Interface implemented by each channel backend (voice, webchat, messaging, portal)."""

    @property
    @abstractmethod
    def channel_type(self) -> ChannelType:
        """Return the ChannelType handled by this driver."""

    @abstractmethod
    async def start_session(self, session: "ManagedSession") -> None:
        """Initiate the outbound or remote session for the given ManagedSession."""

    @abstractmethod
    async def send_instruction(
        self,
        session: "ManagedSession",
        instruction: str,
        *,
        action_payload: dict[str, Any] | None = None,
    ) -> str:
        """Inject a live instruction or user decision into an active session."""

    @abstractmethod
    async def end_session(
        self,
        session: "ManagedSession",
        reason: str = "User requested termination",
    ) -> None:
        """Terminate an active session cleanly."""
