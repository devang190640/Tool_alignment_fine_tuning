"""
Hand-curated tool inventory — the diversity backbone of the dataset.

Diversity in the training data comes from combining these tools with sampled
scenarios (see generate_data.py), NOT from asking an LLM to invent tools. That's
what keeps the data from collapsing onto a handful of near-duplicates.

Each tool: name, description, and parameters. Each parameter carries a `gen`
hint (e.g. "city", "amount") that generate_data.py uses to sample a plausible
value, plus `required`. `enum` params restrict to a fixed value set.
"""


def P(name, gen, required=True, enum=None, desc=""):
    p = {"name": name, "type": "string", "required": required, "gen": gen, "description": desc}
    if enum is not None:
        p["enum"] = enum
        p["gen"] = "enum"
    return p


TOOLS: list[dict] = [
    # --- weather / location ---
    {"name": "get_current_weather", "description": "Get the current weather for a city.",
     "parameters": [P("city", "city"), P("units", "enum", required=False, enum=["celsius", "fahrenheit"])]},
    {"name": "get_forecast", "description": "Get an N-day weather forecast for a city.",
     "parameters": [P("city", "city"), P("days", "count")]},
    {"name": "get_air_quality", "description": "Get the air quality index for a city.",
     "parameters": [P("city", "city")]},
    # --- finance ---
    {"name": "get_stock_price", "description": "Get the latest price for a stock ticker.",
     "parameters": [P("ticker", "ticker")]},
    {"name": "convert_currency", "description": "Convert an amount from one currency to another.",
     "parameters": [P("amount", "amount"), P("from_currency", "currency"), P("to_currency", "currency")]},
    {"name": "get_exchange_rate", "description": "Get the exchange rate between two currencies.",
     "parameters": [P("from_currency", "currency"), P("to_currency", "currency")]},
    {"name": "list_transactions", "description": "List recent transactions for an account.",
     "parameters": [P("account_id", "account_id"), P("limit", "count", required=False)]},
    # --- e-commerce / support ---
    {"name": "search_orders", "description": "Look up an order by its ID.",
     "parameters": [P("order_id", "order_id")]},
    {"name": "issue_refund", "description": "Issue a refund for an order.",
     "parameters": [P("order_id", "order_id"), P("amount", "amount")]},
    {"name": "track_shipment", "description": "Get the delivery status of a shipment.",
     "parameters": [P("tracking_id", "tracking_id")]},
    {"name": "cancel_order", "description": "Cancel an order that hasn't shipped.",
     "parameters": [P("order_id", "order_id"), P("reason", "reason", required=False)]},
    {"name": "check_stock", "description": "Check inventory for a product at a store.",
     "parameters": [P("product", "product"), P("store_id", "store_id", required=False)]},
    {"name": "apply_discount_code", "description": "Apply a discount code to a cart.",
     "parameters": [P("cart_id", "cart_id"), P("code", "code")]},
    # --- calendar / productivity ---
    {"name": "create_event", "description": "Create a calendar event.",
     "parameters": [P("title", "title"), P("date", "date"), P("time", "time")]},
    {"name": "list_events", "description": "List calendar events on a given date.",
     "parameters": [P("date", "date")]},
    {"name": "set_reminder", "description": "Set a reminder at a specific time.",
     "parameters": [P("text", "title"), P("datetime", "datetime")]},
    {"name": "cancel_event", "description": "Cancel a calendar event by ID.",
     "parameters": [P("event_id", "event_id")]},
    # --- communication ---
    {"name": "send_email", "description": "Send an email.",
     "parameters": [P("to", "email"), P("subject", "title"), P("body", "sentence")]},
    {"name": "send_sms", "description": "Send an SMS text message.",
     "parameters": [P("phone", "phone"), P("message", "sentence")]},
    {"name": "post_slack_message", "description": "Post a message to a Slack channel.",
     "parameters": [P("channel", "channel"), P("text", "sentence")]},
    # --- travel ---
    {"name": "search_flights", "description": "Search flights between two cities on a date.",
     "parameters": [P("origin", "city"), P("destination", "city"), P("date", "date")]},
    {"name": "book_hotel", "description": "Book a hotel room in a city.",
     "parameters": [P("city", "city"), P("check_in", "date"), P("nights", "count")]},
    {"name": "get_directions", "description": "Get directions between two locations.",
     "parameters": [P("origin", "city"), P("destination", "city"),
                    P("mode", "enum", required=False, enum=["driving", "walking", "transit"])]},
    # --- files / storage ---
    {"name": "search_files", "description": "Search files by keyword.",
     "parameters": [P("query", "query_str")]},
    {"name": "read_file", "description": "Read the contents of a file by path.",
     "parameters": [P("path", "path")]},
    {"name": "delete_file", "description": "Delete a file by path.",
     "parameters": [P("path", "path")]},
    {"name": "share_file", "description": "Share a file with a user by email.",
     "parameters": [P("path", "path"), P("email", "email")]},
    # --- devops / data ---
    {"name": "restart_service", "description": "Restart a named service.",
     "parameters": [P("service", "service")]},
    {"name": "get_logs", "description": "Fetch recent logs for a service.",
     "parameters": [P("service", "service"), P("lines", "count", required=False)]},
    {"name": "run_query", "description": "Run a read-only SQL query against a database.",
     "parameters": [P("database", "database"), P("sql", "sql")]},
    {"name": "scale_deployment", "description": "Scale a deployment to N replicas.",
     "parameters": [P("deployment", "service"), P("replicas", "count")]},
    # --- media / misc ---
    {"name": "play_song", "description": "Play a song by title.",
     "parameters": [P("title", "song")]},
    {"name": "set_timer", "description": "Start a countdown timer.",
     "parameters": [P("minutes", "count")]},
    {"name": "translate_text", "description": "Translate text into a target language.",
     "parameters": [P("text", "sentence"), P("target_language", "language")]},
    {"name": "create_note", "description": "Create a text note.",
     "parameters": [P("title", "title"), P("content", "sentence")]},
    {"name": "get_news", "description": "Get top news headlines for a topic.",
     "parameters": [P("topic", "topic"), P("count", "count", required=False)]},
    {"name": "book_ride", "description": "Book a ride from a pickup to a destination.",
     "parameters": [P("pickup", "city"), P("destination", "city")]},
    {"name": "add_to_cart", "description": "Add a product to the shopping cart.",
     "parameters": [P("product", "product"), P("quantity", "count", required=False)]},
    {"name": "get_account_balance", "description": "Get the balance of an account.",
     "parameters": [P("account_id", "account_id")]},
    {"name": "schedule_meeting", "description": "Schedule a meeting with an attendee.",
     "parameters": [P("attendee_email", "email"), P("date", "date"), P("time", "time")]},
]


def tool_by_name() -> dict:
    return {t["name"]: t for t in TOOLS}


def public_schema(tool: dict) -> dict:
    """The tool as shown to the model (drops the internal `gen` hint)."""
    return {
        "name": tool["name"],
        "description": tool["description"],
        "parameters": [
            {k: v for k, v in p.items() if k != "gen"} for p in tool["parameters"]
        ],
    }
