
"""Compare weak, strong zero-shot and few-shot ticket classification."""

from pathlib import Path

import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


TICKETS_FILE = Path("data/raw/tickets.csv")
EXAMPLES_FILE = Path("data/raw/few_shot_examples.csv")
OUTPUT_FILE = Path("outputs/ticket_classification.csv")

LABELS = ["billing", "signal", "plan_change", "cancellation"]


# Experiment 1: Deliberately weak prompt.
WEAK_PROMPT = """
TICKET CLASSIFIER
Classify the ticket.
"""


# Experiment 2: Strong zero-shot prompt.
STRONG_PROMPT = """
TICKET CLASSIFIER

You are a Tata Play customer support ticket classifier.

Classify the customer's ticket into exactly one of these four labels:

billing
signal
plan_change
cancellation

Category definitions:
- billing: payment, recharge, deduction, incorrect bill, extra charge or refund.
- signal: no signal, picture problems, freezing, pixelation or set-top box faults.
- plan_change: upgrade, downgrade, pack change or channel additions/removals.
- cancellation: closing, cancelling, stopping or disconnecting the subscription.

Rules:
- Read the complete ticket and identify the customer's main intent.
- Select only one of the four allowed labels.
- Never create a new label.
- Return only the label, with no explanation or punctuation.
"""


def build_few_shot_prompt(examples):
    """Build the strong prompt followed by the 13 supplied examples."""

    example_text = "\n\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}"
        for row in examples.itertuples(index=False)
    )

    return STRONG_PROMPT + """

Use the following examples to guide your classification:

""" + example_text + """

Classify the next ticket using exactly one of the four allowed labels.
Return only the label.
"""


def call_model(prompt_value):
    """Convert a LangChain prompt value to messages and call the LLM."""

    messages = prompt_value.to_messages()

    # Convert LangChain messages into the format expected by llm_client.
    api_messages = [
    {
        "role": "user" if message.type == "human" else message.type,
        "content": message.content,
    }
    for message in messages
    ]

    return call_llm(
        api_messages,
        temperature=0.0,
        max_tokens=30,
    )


def run_experiment(name, system_prompt, tickets):
    """Run one classification experiment and return predictions and metrics."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}"),
    ])

    chain = prompt | call_model | StrOutputParser()

    # Reset the mock counter before each experiment.
    mock_llm.reset()

    predictions = []

    for index, ticket in enumerate(tickets, start=1):
        try:
            prediction = chain.invoke({"ticket": ticket})
            prediction = prediction.strip().lower()
        except Exception as error:
            print(
                f"{name}: error on ticket {index}: {error}"
            )
            prediction = ""

        predictions.append(prediction)

        if index % 25 == 0 or index == len(tickets):
            print(f"{name}: classified {index}/{len(tickets)}")

    valid_count = sum(
        prediction in LABELS for prediction in predictions
    )

    total_calls = mock_llm._state["calls"]
    recovered_calls = total_calls - len(tickets)

    print(f"\n{name} RESULTS")
    print("-" * 40)
    print("Tickets:", len(tickets))
    print("Valid labels:", valid_count)
    print("Invalid labels:", len(tickets) - valid_count)
    print("Mock API calls:", total_calls)
    print("Rate-limit calls recovered:", recovered_calls)

    return predictions, {
        "prompt": name,
        "valid_labels": valid_count,
        "accuracy": None,
        "mock_api_calls": total_calls,
        "rate_limit_calls_recovered": recovered_calls,
    }


def main():
    """Run all three experiments and save the comparison."""

    tickets_df = pd.read_csv(TICKETS_FILE)
    examples_df = pd.read_csv(EXAMPLES_FILE)

    # Remove unreadable tickets.
    tickets_df = tickets_df[
        tickets_df["text"].notna()
        & (tickets_df["text"].astype(str).str.strip() != "...")
    ].copy()

    if len(tickets_df) != 146:
        raise ValueError(
            f"Expected 146 readable tickets, found {len(tickets_df)}"
        )

    if len(examples_df) != 13:
        raise ValueError(
            f"Expected 13 few-shot examples, found {len(examples_df)}"
        )

    if not set(examples_df["label"]).issubset(set(LABELS)):
        raise ValueError("Few-shot examples contain an invalid label.")

    print("Readable tickets:", len(tickets_df))
    print("Few-shot examples:", len(examples_df))

    few_shot_prompt = build_few_shot_prompt(examples_df)

    # Run the three independent experiments.
    weak_predictions, weak_metrics = run_experiment(
        "WEAK PROMPT",
        WEAK_PROMPT,
        tickets_df["text"].tolist(),
    )

    zero_predictions, zero_metrics = run_experiment(
        "STRONG ZERO-SHOT",
        STRONG_PROMPT,
        tickets_df["text"].tolist(),
    )

    few_predictions, few_metrics = run_experiment(
        "FEW-SHOT",
        few_shot_prompt,
        tickets_df["text"].tolist(),
    )

    # Evaluate predictions against the ground-truth labels.
    results = pd.DataFrame({
        "ticket_id": tickets_df["ticket_id"].values,
        "true_category": tickets_df["true_category"].values,
        "zero_shot": zero_predictions,
        "few_shot": few_predictions,
    })

    results["zero_shot_correct"] = (
        results["true_category"] == results["zero_shot"]
    )

    results["few_shot_correct"] = (
        results["true_category"] == results["few_shot"]
    )

    zero_accuracy = (
        results["zero_shot_correct"].mean()
    )

    few_accuracy = (
        results["few_shot_correct"].mean()
    )

    zero_metrics["accuracy"] = zero_accuracy
    few_metrics["accuracy"] = few_accuracy

    weak_metrics["accuracy"] = (
        results["true_category"] == weak_predictions
    ).mean()

    print("\nFINAL COMPARISON")
    print("=" * 60)

    for metrics in [
        weak_metrics,
        zero_metrics,
        few_metrics,
    ]:
        print(
            f"{metrics['prompt']}: "
            f"valid={metrics['valid_labels']}/146, "
            f"accuracy={metrics['accuracy']:.2%}, "
            f"API calls={metrics['mock_api_calls']}, "
            f"recovered rate limits="
            f"{metrics['rate_limit_calls_recovered']}"
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Save exactly the four columns required by the assignment.
    results[
        ["ticket_id", "true_category", "zero_shot", "few_shot"]
    ].to_csv(OUTPUT_FILE, index=False)

    # Identify few-shot errors.
    errors = results[
        results["true_category"] != results["few_shot"]
    ]

    print("\nFEW-SHOT MISCLASSIFICATIONS")
    print(errors[
        ["ticket_id", "true_category", "few_shot"]
    ].to_string(index=False))

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
