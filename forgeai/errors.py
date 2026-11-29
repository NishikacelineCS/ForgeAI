"""Errors a reviewer can map to a stage of the factory."""


class ForgeAIError(Exception):
    """Base error. Subclasses name the stage that failed."""


class MissingAPIKeyError(ForgeAIError):
    """GROQ_API_KEY is not set."""


class GroqAPIError(ForgeAIError):
    """The Groq API failed after retries."""


class MalformedLLMResponse(ForgeAIError):
    """The model reply was not valid JSON after retries."""


class EmptyDocumentsError(ForgeAIError):
    """The document folder has no readable documents."""


class MissingDocumentsError(ForgeAIError):
    """The document folder is missing or a named file cannot be read."""


class GroundabilityStop(ForgeAIError):
    """Every requested topic is unsupported. No agent is generated."""


class AgentRunError(ForgeAIError):
    """The chat runner could not complete a turn."""
