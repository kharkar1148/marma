"""The default tag vocabulary the LLM chooses from when storing a memory."""

TAG_GROUPS: dict[str, tuple[str, ...]] = {
    "Money": ("budget", "savings", "expenses"),
    "Travel": ("travel", "packing", "booking"),
    "Health": ("health", "fitness"),
    "Work": ("work", "career"),
    "Home": ("home",),
    "People": ("family", "friends"),
    "Lifestyle": ("learning", "preferences"),
}

ALLOWED_TAGS: tuple[str, ...] = tuple(
    tag for tags in TAG_GROUPS.values() for tag in tags
)
