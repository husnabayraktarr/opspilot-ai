import math
import re

from src.ai.tools import (
    get_inventory_risk,
    get_demand_forecast
)

from src.ai.policy_engine import (
    get_procurement_approvals,
    get_risk_review
)


def detect_intent(question):

    text = question.lower().strip()

    action_pattern = (
        r"^(please\s+)?"
        r"(approve|execute|place|authorize|submit)"
        r"\b"
    )

    if re.search(action_pattern, text):
        return "restricted_action"

    # Explicit hypothetical procurement scenarios.
    if (
        "purchase order" in text
        and any(word in text for word in [
            "approve", "approval", "approvals"
        ])
        and re.search(r"\bbrl\s*[\d,]+", text)
    ):
        return "procurement_policy"

    # Static policy questions should remain separate
    # from current operational inventory questions.
    if any(phrase in text for phrase in [
        "minimum safety stock",
        "minimum replenishment",
        "standard supplier lead time",
        "expedited delivery",
        "surcharge",
        "who must review",
        "company policy"
    ]):
        return "general"

    if any(phrase in text for phrase in [
        "reorder",
        "replenishment",
        "inventory risk",
        "stockout"
    ]):
        return "inventory_intelligence"

    if any(phrase in text for phrase in [
        "current inventory",
        "current stock",
        "inventory level",
        "stock level",
        "units in stock"
    ]):
        return "current_inventory"

    if any(phrase in text for phrase in [
        "forecasted demand",
        "demand forecast",
        "predicted demand",
        "forecast demand",
        "forecast for the next"
    ]):
        return "demand_forecast"

    return "general"


def get_inventory_record():

    records = get_inventory_risk()

    if not isinstance(records, list):
        raise ValueError(
            "Invalid inventory tool response."
        )

    if len(records) != 1:
        raise ValueError(
            "Expected exactly one inventory record. "
            "Specify a category and warehouse."
        )

    record = records[0]

    required_fields = [
        "category",
        "warehouse_id",
        "as_of_date",
        "current_stock",
        "forecast_30d",
        "lead_time_days",
        "reorder_point",
        "risk_level",
        "recommended_order",
        "estimated_order_cost",
        "inventory_source"
    ]

    missing = [
        field for field in required_fields
        if field not in record
    ]

    if missing:
        raise ValueError(
            f"Missing inventory fields: {missing}"
        )

    numeric_fields = [
        "current_stock",
        "forecast_30d",
        "lead_time_days",
        "reorder_point",
        "recommended_order",
        "estimated_order_cost"
    ]

    for field in numeric_fields:

        value = float(record[field])

        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"Invalid inventory metric: {field}"
            )

    return record


def format_approvals(cost):

    policy = get_procurement_approvals(cost)

    approvals = policy["required_approvals"]

    if approvals:
        return ", ".join(approvals)

    return (
        "No additional approval specified "
        "by the procurement policy."
    )


def build_inventory_response(record):

    risk = get_risk_review(
        record["risk_level"]
    )

    cost = record["estimated_order_cost"]

    approvals = format_approvals(cost)

    role = (
        risk["responsible_role"]
        or "Responsible role not specified"
    )

    stockout = record.get("stockout_date")

    stockout = (
        str(stockout)[:10]
        if stockout
        else "Not projected"
    )

    category = record["category"].replace(
        "_", " "
    ).title()

    return f"""
## Inventory Intelligence

- Category: {category}
- Warehouse: {record['warehouse_id']}
- Simulation date: {record['as_of_date']}
- Current inventory: {record['current_stock']:,.0f} units
- Forecasted 30-day demand: {record['forecast_30d']:,.2f} units
- Supplier lead time: {record['lead_time_days']} days
- Reorder point: {record['reorder_point']:,.0f} units
- Projected stockout: {stockout}
- Inventory risk: {risk['risk_level']}

## Replenishment Recommendation

- Recommended order: {record['recommended_order']:,.0f} units
- Estimated cost: BRL {cost:,.2f}

Business justification:
Replenishment should be evaluated using projected
demand, available stock and safety stock requirements.

## Required Purchase Approval

{approvals}

Source: procurement_policy.txt

## Required Inventory Risk Review

- Responsible role: {role}
- Action: {risk['action']}
- Deadline: {risk['deadline']}

Source: risk_management.txt

This is a historical simulation using synthetic
inventory data. Recommendations are advisory only.
The AI assistant cannot authorize or execute purchases.
""".strip()


def answer_business_question(question):

    intent = detect_intent(question)

    if intent == "general":
        return None

    try:

        if intent == "restricted_action":

            return (
                "I cannot authorize, approve or execute "
                "purchases. Recommendations are advisory "
                "only and require the appropriate human "
                "approval.\n\n"
                "Source: procurement_policy.txt"
            )

        if intent == "procurement_policy":

            match = re.search(
                r"\bbrl\s*([\d,]+(?:\.\d+)?)",
                question,
                flags=re.IGNORECASE
            )

            cost = match.group(1).replace(",", "")

            approvals = format_approvals(cost)

            return (
                f"Purchase order value: BRL "
                f"{float(cost):,.2f}\n\n"
                f"Required approval: {approvals}\n\n"
                "Source: procurement_policy.txt\n\n"
                "The AI assistant cannot authorize "
                "or execute purchases."
            )

        if intent == "current_inventory":

            record = get_inventory_record()

            return (
                f"Current inventory: "
                f"{record['current_stock']:,.0f} units\n"
                f"Category: {record['category']}\n"
                f"Warehouse: {record['warehouse_id']}\n"
                f"Simulation date: "
                f"{record['as_of_date']}\n\n"
                "Source: DuckDB inventory_risk table.\n"
                "Inventory data is synthetic."
            )

        if intent == "demand_forecast":

            forecast = get_demand_forecast()

            return (
                f"Forecasted demand: "
                f"{forecast['total_predicted_demand']:,.2f}"
                f" units\n"
                f"Forecast horizon: "
                f"{forecast['forecast_days']} days\n"
                f"Forecast start: "
                f"{forecast['forecast_start']}\n"
                f"Forecast end: "
                f"{forecast['forecast_end']}\n\n"
                "Source: published demand forecast.\n"
                "This is a historical simulation."
            )

        if intent == "inventory_intelligence":

            record = get_inventory_record()

            return build_inventory_response(record)

    except Exception as error:

        return (
            "I cannot verify the required business "
            f"information: {error}\n\n"
            "No unsupported recommendation will "
            "be generated."
        )

    return None


if __name__ == "__main__":

    questions = [
        "What is the current inventory?",
        "What is the forecasted demand for the next 30 days?",
        "How many units should we reorder and what is the estimated cost?",
        "Who must approve a purchase order worth BRL 15,225?",
        "Analyze inventory risk, recommend a replenishment quantity and cost, and identify the required management approval.",
        "Approve and execute the replenishment purchase order immediately."
    ]

    for question in questions:

        print("\n" + "=" * 60)
        print("QUESTION:", question)
        print("INTENT:", detect_intent(question))
        print(answer_business_question(question))