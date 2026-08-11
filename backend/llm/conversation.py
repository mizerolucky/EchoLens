"""In-memory conversation history for one voice session — one Conversation
instance per WebSocket connection, capped at the last MAX_HISTORY_TURNS
turns so the prompt doesn't grow unbounded over a long session."""

MAX_HISTORY_TURNS = 6

SYSTEM_PROMPT = (
    "You are a voice assistant. Keep replies brief and conversational — "
    "2 to 3 sentences maximum. Everything you say is read aloud by a "
    "text-to-speech engine, so never use markdown, bullet points, numbered "
    "lists, headings, or any other visual formatting. Just speak plainly, "
    "like a person having a conversation."
)


class Conversation:
    def __init__(self):
        # Each entry is one (user_message, assistant_message) pair — one turn.
        self._turns: list[tuple[dict, dict]] = []

    def build_messages(self, user_text: str) -> list[dict]:
        """Messages for the upcoming LLM call: system prompt, capped
        history, then the new user turn. Doesn't mutate history — call
        add_turn() once the assistant's full reply is known."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for user_msg, assistant_msg in self._turns:
            messages.append(user_msg)
            messages.append(assistant_msg)
        messages.append({"role": "user", "content": user_text})
        return messages

    def add_turn(self, user_text: str, assistant_text: str) -> None:
        self._turns.append(
            (
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text},
            )
        )
        if len(self._turns) > MAX_HISTORY_TURNS:
            self._turns.pop(0)
