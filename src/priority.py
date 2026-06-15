HIGH_PRIORITY = [
    "outage",
    "server down",
    "crash",
    "critical",
    "urgent",
    "production",
    "unable login",
    "vpn not working",
    "security breach",
    "system failure"
]

MEDIUM_PRIORITY = [
    "installation",
    "upgrade",
    "configuration",
    "software issue",
    "permission",
    "access request",
    "password reset"
]

LOW_PRIORITY = [
    "information",
    "query",
    "guidance",
    "request",
    "documentation"
]


def assign_priority(ticket_text):

    ticket_text = ticket_text.lower()

    for keyword in HIGH_PRIORITY:
        if keyword in ticket_text:
            return "HIGH"

    for keyword in MEDIUM_PRIORITY:
        if keyword in ticket_text:
            return "MEDIUM"

    return "LOW"


def priority_score(priority):

    scores = {
        "HIGH": 3,
        "MEDIUM": 2,
        "LOW": 1
    }

    return scores[priority]