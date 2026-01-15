from langchain_core.tools import tool
import random

@tool
def get_order_details(order_id: str):
    """Fetches status and items for a given order ID.
    
    Args:
        order_id (str): The ID of the order to look up (e.g., "ORD-123").
    """
    statuses = ["cooking", "delivering", "delivered", "delayed"]
    items = [
        ["Pad Thai", "Coke"],
        ["Green Curry", "Rice", "Water"],
        ["Pizza", "Garlic Bread"],
        ["Sushi Set A", "Miso Soup"]
    ]
    seed = sum(ord(c) for c in order_id)
    random.seed(seed)
    
    selected_status = random.choice(statuses)
    selected_items = random.choice(items)
    eta = f"{random.randint(5, 45)} mins"
    
    return {
        "order_id": order_id,
        "status": selected_status,
        "items": selected_items,
        "eta": eta,
        "rider_location": "Siam Square" if selected_status in ["delivering", "delayed"] else "Restaurant"
    }

@tool
def issue_refund(order_id: str, reason: str, amount: float):
    """Issues a refund to the customer's account.

    Args:
        order_id (str): The ID of the order.
        reason (str): The reason for the refund.
        amount (float): The amount to refund in THB.
    """
    return {
        "status": "success",
        "message": f"Refund of {amount} THB issued for order {order_id}.",
        "reason": reason
    }
