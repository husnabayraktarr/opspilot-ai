from decimal import Decimal


PROCUREMENT_SOURCE = "procurement_policy.txt"
RISK_SOURCE = "risk_management.txt"


def get_procurement_approvals(order_cost):

    cost = Decimal(str(order_cost))

    if not cost.is_finite() or cost < 0:
        raise ValueError(
            "Order cost must be finite and non-negative."
        )

    approvals = []

    if cost > Decimal("10000"):
        approvals.append("Procurement manager")

    if cost > Decimal("50000"):
        approvals.append("Finance director")

    return {
        "order_cost_brl": float(cost),
        "required_approvals": approvals,
        "approval_required": bool(approvals),
        "source": PROCUREMENT_SOURCE,
        "advisory_only": True,
        "execution_allowed": False
    }


def get_risk_review(risk_level):

    level = str(risk_level).strip().upper()

    rules = {
        "CRITICAL": {
            "responsible_role": "Supply chain director",
            "deadline": "Immediately",
            "action": "Escalate inventory risk"
        },
        "HIGH": {
            "responsible_role": "Inventory manager",
            "deadline": "Within 24 hours",
            "action": "Review inventory risk"
        },
        "MEDIUM": {
            "responsible_role": None,
            "deadline": "Within three business days",
            "action": "Review inventory risk"
        },
        "LOW": {
            "responsible_role": None,
            "deadline": "Routine monitoring",
            "action": "Monitor inventory risk"
        }
    }

    if level not in rules:
        raise ValueError(
            f"Unsupported inventory risk level: {level}"
        )

    return {
        "risk_level": level,
        **rules[level],
        "source": RISK_SOURCE
    }


if __name__ == "__main__":

    import json

    print("PROCUREMENT APPROVAL")
    print(json.dumps(
        get_procurement_approvals(12180),
        indent=2
    ))

    print("\nINVENTORY RISK REVIEW")
    print(json.dumps(
        get_risk_review("HIGH"),
        indent=2
    ))