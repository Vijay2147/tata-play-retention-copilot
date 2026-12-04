
"""Validated Tata Play ticket extraction with retries and graceful failure."""

import json
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
import mock_llm

from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

from llm_client import call_llm


INPUT_FILE = Path("data/raw/tickets.csv")
OUTPUT_FILE = Path("outputs/ticket_extractions.jsonl")

MAX_RETRIES = 2
logical_requests = 0


class TicketRecord(BaseModel):
    """Validated structured information extracted from a ticket."""

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other",
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


# Pydantic parser validates the model response against TicketRecord.
parser = PydanticOutputParser(pydantic_object=TicketRecord)


SYSTEM_PROMPT = """
TICKET EXTRACTOR

You are a Tata Play customer support information extraction assistant.

Extract the following fields from the customer's ticket:
- subscriber_id: subscriber ID if present, otherwise null.
- category: billing, signal, plan_change, cancellation or other.
- urgency: integer from 1 to 5.
- wants_refund: true if the customer wants a refund, otherwise false.

Follow the required JSON schema exactly.
Do not include explanations, markdown or additional text.

{format_instructions}
"""


# Insert Pydantic's schema instructions using the partial method.
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{ticket}"),
]).partial(
    format_instructions=parser.get_format_instructions()
)


def call_model(prompt_value):
    """Send LangChain messages to the existing LLM client."""

    global logical_requests

    if hasattr(prompt_value, "to_messages"):
        messages = prompt_value.to_messages()
        api_messages = []

        for message in messages:
            role = {
                "human": "user",
                "ai": "assistant",
            }.get(message.type, message.type)

            api_messages.append({
                "role": role,
                "content": message.content,
            })

    else:
        # Retry messages are already in chat-completion format.
        api_messages = prompt_value

    logical_requests += 1

    return call_llm(
        api_messages,
        temperature=0.0,
        max_tokens=300,
    )


# Required LangChain pipe-operator chain.
chain = prompt | call_model | parser


def extract_ticket(ticket_text):
    """Extract one ticket, retry validation failures and handle final failure."""

    attempts = 0
    messages = None
    first_error = None

    # Initial attempt.
    attempts += 1

    prompt_value = prompt.invoke({
        "ticket": ticket_text
    })

    try:
        record = chain.invoke({
            "ticket": ticket_text
        })

        return record, "success", attempts, False

    except OutputParserException as error:
        first_error = str(error)

        # Preserve the original prompt messages.
        messages = prompt_value.to_messages()

        bad_response = error.llm_output or ""

        messages = [
            {
                "role": {
                    "human": "user",
                    "ai": "assistant",
                }.get(message.type, message.type),
                "content": message.content,
            }
            for message in messages
        ]

        messages.append({
            "role": "assistant",
            "content": bad_response,
        })

        first_attempt_failed = True

    # Retry up to two times.
    for retry_number in range(MAX_RETRIES):

        validation_message = (
            "VALIDATION ERROR: "
            + first_error
        )

        messages.append({
            "role": "user",
            "content": validation_message,
        })

        attempts += 1

        try:
            response_text = call_model(messages)
            record = parser.parse(response_text)

            return record, "success", attempts, first_attempt_failed

        except OutputParserException as error:
            first_error = str(error)

            # Append the model's latest invalid response.
            messages.append({
                "role": "assistant",
                "content": error.llm_output or "",
            })

    # Do not stop the full run when a ticket cannot be extracted.
    return None, "manual_review", attempts, first_attempt_failed


def main():
    """Process all tickets in file order and save JSONL results."""

    global logical_requests

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "ticket_id",
        "subscriber_id",
        "text",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    # Reset the mock counter before the independent extraction run.
    mock_llm.reset()
    logical_requests = 0

    results = []

    first_attempt_failures = 0
    first_attempt_successes = 0
    retry_successes = 0
    manual_reviews = 0

    for index, row in df.iterrows():

        record, status, attempts, first_failed = extract_ticket(
            str(row["text"])
        )

        if first_failed:
            first_attempt_failures += 1
        else:
            first_attempt_successes += 1

        if status == "success" and attempts > 1:
            retry_successes += 1

        if status == "manual_review":
            manual_reviews += 1

        result = {
            "ticket_id": row["ticket_id"],
            "status": status,
            "attempts": attempts,
            "record": (
                record.model_dump()
                if record is not None
                else None
            ),
        }

        results.append(result)

        if (index + 1) % 25 == 0 or index + 1 == len(df):
            print(
                f"Processed {index + 1}/{len(df)} tickets"
            )

    # Save one JSON object per line.
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    # Summary metrics.
    valid_records = [
        item["record"]
        for item in results
        if item["record"] is not None
    ]

    wants_refund_count = sum(
        record["wants_refund"]
        for record in valid_records
    )

    null_subscriber_count = sum(
        record["subscriber_id"] is None
        for record in valid_records
    )

    total_mock_calls = mock_llm._state["calls"]

    recovered_rate_limits = (
        total_mock_calls - logical_requests
    )

    print("\nTICKET EXTRACTION RESULTS")
    print("=" * 50)

    print("Total tickets:", len(df))
    print("Valid on first attempt:", first_attempt_successes)
    print("Valid after retry:", retry_successes)
    print("Manual review:", manual_reviews)
    print("First-attempt failures:", first_attempt_failures)

    print("\nVALID RECORD ANALYSIS")
    print("-" * 50)

    print("Valid records:", len(valid_records))
    print("wants_refund = True:", wants_refund_count)
    print("Null subscriber_id:", null_subscriber_count)

    print("\nAPI METRICS")
    print("-" * 50)

    print("Logical LLM requests:", logical_requests)
    print("Total mock API calls:", total_mock_calls)
    print("Recovered rate-limit responses:", recovered_rate_limits)

    print("\nSaved extraction results to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
