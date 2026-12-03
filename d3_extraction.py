
import json
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

import mock_llm
from llm_client import call_llm


class TicketRecord(BaseModel):
    """Validated structure for an extracted support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal[
        "billing", "signal", "plan_change", "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demonstrate_validation():
    """Demonstrate Pydantic conversion and validation errors."""
    print("\n--- PYDANTIC VALIDATION DEMONSTRATIONS ---")

    valid = TicketRecord(
        subscriber_id="TP001",
        category="billing",
        urgency="3",
        wants_refund=True
    )
    print("String urgency converted to:", valid.urgency)
    print("Converted type:", type(valid.urgency).__name__)

    test_cases = [
        {
            "name": "Invalid urgency",
            "data": {
                "subscriber_id": "TP001",
                "category": "billing",
                "urgency": 9,
                "wants_refund": True
            }
        },
        {
            "name": "Invalid category",
            "data": {
                "subscriber_id": "TP001",
                "category": "refund",
                "urgency": 3,
                "wants_refund": True
            }
        }
    ]

    for test in test_cases:
        try:
            TicketRecord(**test["data"])
        except ValidationError as exc:
            for error in exc.errors():
                print(
                    test["name"],
                    "| Field:", error["loc"][0],
                    "| Error type:", error["type"]
                )


def prompt_to_messages(prompt_value):
    """Convert LangChain messages into chat API message dictionaries."""
    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = []

    for message in prompt_value.to_messages():
        messages.append({
            "role": role_map[message.type],
            "content": message.content
        })

    return messages


def extraction_function(prompt_value):
    """Send the extraction prompt to the configured chat API."""
    messages = prompt_to_messages(prompt_value)
    return call_llm(messages, temperature=0.0, max_tokens=300)


def classify_first_failure(reply):
    """Identify whether the first reply failed JSON parsing or schema validation."""
    try:
        json.loads(reply)
        return "schema_error"
    except (json.JSONDecodeError, TypeError):
        return "invalid_json"



def extract_ticket(ticket_text, prompt, parser, chain):
    """Extract one ticket with up to two validation retries."""
    prompt_value = prompt.invoke({"ticket_text": ticket_text})
    messages = prompt_to_messages(prompt_value)

    attempts = 1

    try:
        record = chain.invoke({"ticket_text": ticket_text})
        return record, "valid", attempts, None

    except Exception as exc:
        bad_reply = getattr(exc, "llm_output", None)
        error_text = str(exc)

        if bad_reply is None:
            bad_reply = error_text

        first_failure = classify_first_failure(bad_reply)

    for retry_number in range(2):
        attempts += 1

        messages.append({
            "role": "assistant",
            "content": bad_reply
        })

        messages.append({
            "role": "user",
            "content": "VALIDATION ERROR: " + error_text
        })

        try:
            corrected_reply = call_llm(
                messages,
                temperature=0.0,
                max_tokens=300
            )

            record = parser.parse(corrected_reply)

            return record, "valid", attempts, first_failure

        except Exception as exc:
            bad_reply = getattr(exc, "llm_output", None)

            if bad_reply is None:
                bad_reply = corrected_reply if "corrected_reply" in locals() else str(exc)

            error_text = str(exc)

    return None, "manual_review", attempts, first_failure


def main():
    """Process all tickets and save validated extraction results."""
    demonstrate_validation()

    tickets = pd.read_csv("data/raw/tickets.csv")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR\n"
            "Extract the ticket information into the required structure.\n"
            "{format_instructions}"
        ),
        ("human", "{ticket_text}")
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | extraction_function | parser

    mock_llm.reset()

    results = []
    status_counts = {
        "first_attempt_valid": 0,
        "valid_after_retry": 0,
        "manual_review": 0
    }

    failure_counts = {
        "invalid_json": 0,
        "schema_error": 0
    }

    original_post = mock_llm.post
    statuses = []

    def tracked_post(*args, **kwargs):
        """Track mock API response status codes."""
        response = original_post(*args, **kwargs)
        statuses.append(response.status_code)
        return response

    mock_llm.post = tracked_post

    try:
        # Preserve original ticket file order.
        for _, row in tickets.iterrows():
            record, status, attempts, first_failure = extract_ticket(
                str(row["text"]),
                prompt,
                parser,
                chain
            )

            if first_failure:
                failure_counts[first_failure] += 1

            if status == "valid" and attempts == 1:
                status_counts["first_attempt_valid"] += 1

            elif status == "valid":
                status_counts["valid_after_retry"] += 1

            else:
                status_counts["manual_review"] += 1

            results.append({
                "ticket_id": row["ticket_id"],
                "status": status,
                "attempts": attempts,
                "record": (
                    json.loads(record.model_dump_json())
                    if record is not None else None
                )
            })

    finally:
        mock_llm.post = original_post

    output_path = Path("outputs/ticket_extractions.jsonl")
    output_path.parent.mkdir(exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    valid_records = [
        item["record"] for item in results
        if item["record"] is not None
    ]

    print("\n--- EXTRACTION RESULTS ---")
    print("Total tickets:", len(results))
    print("Valid on first attempt:", status_counts["first_attempt_valid"])
    print("Valid after retry:", status_counts["valid_after_retry"])
    print("Manual review:", status_counts["manual_review"])

    print("\nFirst-attempt failure types:")
    print("Invalid JSON:", failure_counts["invalid_json"])
    print("Schema errors:", failure_counts["schema_error"])

    print("\nRecovered rate limits:", statuses.count(429))
    print(
        "Wants refund = true:",
        sum(item["wants_refund"] for item in valid_records)
    )
    print(
        "Null subscriber IDs:",
        sum(item["subscriber_id"] is None for item in valid_records)
    )

    print("\nOUTPUT SAVED:", output_path)


if __name__ == "__main__":
    main()
