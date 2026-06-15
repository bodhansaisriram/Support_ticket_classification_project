TEAM_MAPPING = {

    "Hardware":
        "Infrastructure Team",

    "Access":
        "Identity Management Team",

    "Storage":
        "Storage Team",

    "Purchase":
        "Procurement Team",

    "HR Support":
        "HR Team",

    "Administrative Rights":
        "Security Team",

    "Internal Project":
        "Project Team",

    "Miscellaneous":
        "General Support Team"
}


def get_team(category):

    return TEAM_MAPPING.get(
        category,
        "Support Team"
    )