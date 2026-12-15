"""Webchat channel driver, enterprise widget adapters, and prompts."""

from service_seeker.channels.webchat.adapters import (
    KNOWN_WIDGET_ADAPTERS,
    CaptchaDetectedError,
    ChatSurface,
    PreChatFormResult,
    WidgetAdapter,
    detect_and_fill_prechat_form,
    detect_captcha_or_bot_gate,
    discover_chat_surface,
)
from service_seeker.channels.webchat.driver import WebchatChannelDriver
from service_seeker.channels.webchat.prompts import (
    WEBCHAT_TOOLS,
    build_webchat_system_instructions,
)

__all__ = [
    "CaptchaDetectedError",
    "ChatSurface",
    "KNOWN_WIDGET_ADAPTERS",
    "PreChatFormResult",
    "WEBCHAT_TOOLS",
    "WebchatChannelDriver",
    "WidgetAdapter",
    "build_webchat_system_instructions",
    "detect_and_fill_prechat_form",
    "detect_captcha_or_bot_gate",
    "discover_chat_surface",
]
