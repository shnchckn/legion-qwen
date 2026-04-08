"""
Conversation templates for LEGION-Qwen.

Defines the prompt formats for explanation-only and localization+explanation modes.
Follows Qwen2.5-VL's chat template format.
"""

EXP_ONLY_SYSTEM = ""

EXP_ONLY_USER_TEMPLATE = (
    "Analyze this image for signs of AI generation. "
    "If you detect any artifacts, provide a detailed explanation of each artifact type and why it appears artificial."
)


LOC_EXP_SYSTEM = ""

LOC_EXP_USER_TEMPLATE = (
    "Analyze this image for signs of AI generation."
    "If you detect any artifacts, provide a detailed explanation of each artifact type and why it appears artificial."
)


def build_conversation(mode: str, is_synthetic: bool = True) -> list:
    """
    Build a conversation in Qwen2.5-VL chat format.

    Args:
        mode: "exp_only" or "loc_exp"
        is_synthetic: hint for training data (not used in inference)

    Returns:
        List of message dicts for the processor.
    """
    if mode == "exp_only":
        system_msg = EXP_ONLY_SYSTEM
        user_msg = EXP_ONLY_USER_TEMPLATE
    elif mode == "loc_exp":
        system_msg = LOC_EXP_SYSTEM
        user_msg = LOC_EXP_USER_TEMPLATE
    else:
        raise ValueError(f"Unknown mode: {mode}")

    messages = []
    if system_msg:
        messages.append({"role": "system", "content": system_msg})
    messages.append({
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": user_msg},
        ],
    })
    return messages


def build_training_target(
    mode: str,
    explanation: str,
    artifact_locations: list = None,
) -> str:
    """
    Build the target (assistant) response for training.

    Args:
        mode: "exp_only" or "loc_exp"
        explanation: full explanation text from annotation
        artifact_locations: list of dicts with 'description' keys (loc_exp mode)

    Returns:
        Target string for the assistant response.
    """
    if mode == "exp_only":
        return explanation

    elif mode == "loc_exp":
        if artifact_locations is None:
            return explanation

        # Interleave <SEG> tokens with descriptions
        parts = []
        for loc in artifact_locations:
            desc = loc.get("description", loc.get("explanation", ""))
            parts.append(f"<SEG> {desc}")
        return " ".join(parts)

    else:
        raise ValueError(f"Unknown mode: {mode}")
