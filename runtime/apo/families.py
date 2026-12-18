RULES = ("rule-blocking-due", "rule-shortest", "rule-due")
MEMBERS = (
    *RULES,
    "current-full-type-109311",
    "current-full-type-109337",
    "date-weight-0--109337",
    "date-weight-1--109311",
    "date-weight-1--109337",
)
ALIASES = {"date-weight-0--109311": "current-full-type-109311"}
REFERENCES = {
    "current_five": (*RULES, "current-full-type-109311", "current-full-type-109337"),
    "date_off_five": (*RULES, "current-full-type-109311", "date-weight-0--109337"),
    "date_on_five": (*RULES, "date-weight-1--109311", "date-weight-1--109337"),
    "rules_three": RULES,
}
